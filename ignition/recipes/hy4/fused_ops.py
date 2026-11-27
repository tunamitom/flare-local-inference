"""consult18 P1 (host-bound prefill): one-kernel replacements for eager op chains.

The overlapped prefill is host-bound: one Python thread issues both lanes'
~350 kernels per layer, so the GPU idles. Each function here replaces an eager
chain of tiny torch ops with ONE Triton kernel that reproduces the eager
arithmetic bit for bit:
- every multiply and add is separately rounded (`mul_rn` / `add_rn`, never a
  contracted FMA);
- transcendentals are libdevice's accurate ones (cosf / sinf / exp2f / log2f,
  what torch's float kernels call), never the approximate PTX forms;
- divisions are `div_rn`;
- small source-axis sums run in torch's order.
Bit-exactness against the eager path is the gate (tests on CUDA, and the
serve's numerics hash must not move when a switch flips).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["dequant_rows_int8", "dequant_slots_int8", "dequant_slots_int8_blk32", "ihc_post_pre_split", "quant_rows_int8", "moe_route", "scores_only_select", "merge_head_major", "rms_norm", "rope_interleaved", "mrope_interleaved", "sigmoid_gate", "swiglu_f32", "store_owned_rows", "candidate_pick", "rms_norm_tree", "index_key_prep", "latent_prep", "expand_gate", "index_scores_fused", "index_scores_prefill_fused", "quant_owner_blocks_int8", "quant_owner_blocks_int8_blk32", "lse_switch_merge_int8", "lse_switch_merge_partner_int8", "lse_switch_merge_mine_int8", "lse_switch_merge_partner_int8_blk32", "lse_switch_merge_mine_int8_blk32", "lse_final_merge_int8", "lse_final_merge_int8_blk32", "copy_slots_bf16_head_major", "lse_switch_merge_bf16", "lse_final_merge_bf16", "prefetch_weight_l2", "dfly_build_sparse_indices"]

_INV_FREQ = {}


def _inv_freq(rope_dim, theta, device):
    key = (int(rope_dim), float(theta), str(device))
    value = _INV_FREQ.get(key)
    if value is None:
        # Exactly the eager expression (attention.apply_interleaved_rope).
        value = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32)
                                 / rope_dim))
        _INV_FREQ[key] = value.contiguous()
    return value


@triton.jit
def _rope_kernel(x_ptr, out_ptr, pos_ptr, inv_ptr, stride_n, stride_d, D, HEADS, out_stride_n,
                 ROPE: tl.constexpr, BLOCK_D: tl.constexpr):
    n = tl.program_id(0)
    row = n // HEADS
    offs = tl.arange(0, BLOCK_D)
    live = offs < D
    x = tl.load(x_ptr + n * stride_n + offs * stride_d, mask=live, other=0.0)
    start = D - ROPE
    j = offs - start
    rot = live & (offs >= start)
    jj = tl.where(rot, j, 0)
    pair = jj // 2
    even = (jj % 2) == 0
    pos = tl.load(pos_ptr + row).to(tl.float32)
    inv = tl.load(inv_ptr + pair, mask=rot, other=0.0)
    angle = libdevice.mul_rn(pos, inv)
    c = libdevice.cos(angle)
    s = libdevice.sin(angle)
    partner = tl.where(even, offs + 1, offs - 1)
    xp = tl.load(x_ptr + n * stride_n + partner * stride_d, mask=rot, other=0.0).to(tl.float32)
    xf = x.to(tl.float32)
    other = tl.where(even, -xp, xp)
    r = libdevice.add_rn(libdevice.mul_rn(xf, c), libdevice.mul_rn(other, s))
    # rounded to the INPUT dtype, then widened (bitwise the old store when the dtypes match;
    # round 15: BF16 in, FP32 out = rope then .float())
    y = tl.where(rot, r.to(x_ptr.dtype.element_ty).to(out_ptr.dtype.element_ty),
                 x.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + n * out_stride_n + offs, y, mask=live)


def rope_interleaved(x, positions, *, rope_dim, theta, out=None):
    """`attention.apply_interleaved_rope` in one kernel (same output, bitwise).
    `out` (round 15): write into a caller's view of the same shape whose rows
    (all leading dims flattened) are evenly strided with unit last stride."""
    D = int(x.shape[-1])
    rows = int(positions.numel())
    lead = x.shape[:-1]
    n = 1
    for v in lead:
        n *= int(v)
    if n % max(rows, 1):
        raise ValueError("rope rows must cover the positions")
    heads = n // rows if rows else 1
    flat = x if x.dim() == 2 else x.reshape(n, D)     # 2-D views keep their strides
    if out is None:
        out = torch.empty(lead + (D,), dtype=x.dtype, device=x.device)
        out_stride = D
    else:
        out_stride = _even_row_stride(out, lead + (D,), out.dtype)
        if out.dtype != x.dtype and not (x.dtype == torch.bfloat16 and out.dtype == torch.float32):
            raise ValueError("rope out dtype: the input's, or FP32 from BF16")
    if n == 0:
        return out
    inv = _inv_freq(rope_dim, theta, x.device)
    pos = positions.reshape(-1)
    _rope_kernel[(n,)](flat, out, pos, inv, flat.stride(0), flat.stride(1), D, heads, out_stride,
                       ROPE=int(rope_dim), BLOCK_D=triton.next_power_of_2(D))
    return out


@triton.jit
def _mrope_kernel(x_ptr, out_ptr, pos_ptr, inv_ptr, stride_n, stride_d, D, HEADS, out_stride_n,
                  pos_stride_axis, pos_stride_tok,
                  ROPE: tl.constexpr, BLOCK_D: tl.constexpr,
                  S1: tl.constexpr, S2: tl.constexpr):
    """Interleaved 3D M-RoPE (`mrope_interleaved=True`, e.g. section `[12, 10, 10]`).

    Uses the identical libdevice rounding as `_rope_kernel`, selecting T (axis 0),
    H (axis 1: pairs `1, 4, ..., 3*S1-2`), or W (axis 2: pairs `2, 5, ..., 3*S2-1`)
    per rotary pair. Bit-identical to `_rope_kernel` whenever `pos_t == pos_h == pos_w`.
    """
    n = tl.program_id(0)
    row = n // HEADS
    offs = tl.arange(0, BLOCK_D)
    live = offs < D
    x = tl.load(x_ptr + n * stride_n + offs * stride_d, mask=live, other=0.0)
    start = D - ROPE
    j = offs - start
    rot = live & (offs >= start)
    jj = tl.where(rot, j, 0)
    pair = jj // 2
    even = (jj % 2) == 0
    pos_t = tl.load(pos_ptr + row * pos_stride_tok).to(tl.float32)
    pos_h = tl.load(pos_ptr + pos_stride_axis + row * pos_stride_tok).to(tl.float32)
    pos_w = tl.load(pos_ptr + 2 * pos_stride_axis + row * pos_stride_tok).to(tl.float32)
    is_h = (pair < 3 * S1) & ((pair % 3) == 1)
    is_w = (pair < 3 * S2) & ((pair % 3) == 2)
    pos = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos_t))
    inv = tl.load(inv_ptr + pair, mask=rot, other=0.0)
    angle = libdevice.mul_rn(pos, inv)
    c = libdevice.cos(angle)
    s = libdevice.sin(angle)
    partner = tl.where(even, offs + 1, offs - 1)
    xp = tl.load(x_ptr + n * stride_n + partner * stride_d, mask=rot, other=0.0).to(tl.float32)
    xf = x.to(tl.float32)
    other = tl.where(even, -xp, xp)
    r = libdevice.add_rn(libdevice.mul_rn(xf, c), libdevice.mul_rn(other, s))
    y = tl.where(rot, r.to(x_ptr.dtype.element_ty).to(out_ptr.dtype.element_ty),
                 x.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + n * out_stride_n + offs, y, mask=live)


def mrope_interleaved(x, positions, *, rope_dim, theta, mrope_section=(12, 10, 10), out=None):
    """Interleaved 3D M-RoPE on the last `rope_dim` dims of `x` for `[3, T]` positions."""
    if positions.ndim != 2 or int(positions.shape[0]) != 3:
        raise ValueError(f"mrope_interleaved expects [3, T] positions, got {tuple(positions.shape)}")
    s0, s1, s2 = (int(v) for v in mrope_section)
    if s0 + s1 + s2 != int(rope_dim) // 2:
        raise ValueError(
            f"mrope_section {mrope_section} must sum to rope_dim // 2 = {int(rope_dim) // 2}"
        )
    D = int(x.shape[-1])
    rows = int(positions.shape[1])
    lead = x.shape[:-1]
    n = 1
    for v in lead:
        n *= int(v)
    if n % max(rows, 1):
        raise ValueError("mrope rows must cover the positions")
    heads = n // rows if rows else 1
    flat = x if x.dim() == 2 else x.reshape(n, D)
    if out is None:
        out = torch.empty(lead + (D,), dtype=x.dtype, device=x.device)
        out_stride = D
    else:
        out_stride = _even_row_stride(out, lead + (D,), out.dtype)
        if out.dtype != x.dtype and not (x.dtype == torch.bfloat16 and out.dtype == torch.float32):
            raise ValueError("mrope out dtype: the input's, or FP32 from BF16")
    if n == 0:
        return out
    inv = _inv_freq(rope_dim, theta, x.device)
    _mrope_kernel[(n,)](
        flat, out, positions, inv, flat.stride(0), flat.stride(1), D, heads, out_stride,
        positions.stride(0), positions.stride(1),
        ROPE=int(rope_dim), BLOCK_D=triton.next_power_of_2(D), S1=s1, S2=s2,
    )
    return out


def _even_row_stride(out, shape, dtype):
    """The row stride of `out` viewed as [prod(shape[:-1]), shape[-1]] (every
    leading dim flattened), which must be uniform with a unit last stride."""
    if tuple(out.shape) != tuple(shape) or out.dtype != dtype or out.stride(-1) != 1:
        raise ValueError(f"out must be {tuple(shape)} {dtype} with unit last stride")
    if out.dim() == 1:
        return int(shape[-1])
    stride = int(out.stride(-2))
    for d in range(out.dim() - 2, 0, -1):
        if int(out.stride(d - 1)) != int(out.shape[d]) * int(out.stride(d)):
            raise ValueError("out rows must be evenly strided")
    return stride


# --------------------------------------------------------------------------
# Round 15: `rms_norm` (square -> torch mean -> tail) in ONE launch for the
# decode family's few rows. The mean is torch's own reduction tree for a
# contiguous FP32 last-dim mean (ATen Reduce.cuh, vectorized input): block
# width BW from `set_block_dimension`, each thread t keeps 4 accumulators
# acc_i = sum_k x[4 (t + k BW) + i] (sequential in k), combines
# ((acc0 + acc1) + acc2) + acc3, then halves: a shared-memory fold down to 32
# lanes and the shuffle fold with DECREASING offsets 16..1 (this ATen's CUDA
# block_x_reduce), and `* (1 / N)`. The square and the tail are the two
# kernels' own expressions.
# --------------------------------------------------------------------------
@triton.jit
def _halve(v, OFF: tl.constexpr):
    # v[t] + v[t + OFF] for t < OFF  (v has 2 * OFF entries)
    lo, hi = tl.split(tl.permute(tl.reshape(v, [2, OFF]), [1, 0]))
    return lo + hi


@triton.jit
def _tree_mean_sq(base, inv_n, BW: tl.constexpr, K: tl.constexpr):
    """ATen's mean of x^2 over 4 * BW * K contiguous values at `base`."""
    t = tl.arange(0, BW)
    a0 = tl.zeros([BW], dtype=tl.float32)
    a1 = tl.zeros([BW], dtype=tl.float32)
    a2 = tl.zeros([BW], dtype=tl.float32)
    a3 = tl.zeros([BW], dtype=tl.float32)
    for k in tl.static_range(K):
        e = 4 * (t + k * BW)
        v0 = tl.load(base + e + 0).to(tl.float32)
        v1 = tl.load(base + e + 1).to(tl.float32)
        v2 = tl.load(base + e + 2).to(tl.float32)
        v3 = tl.load(base + e + 3).to(tl.float32)
        a0 = a0 + v0 * v0
        a1 = a1 + v1 * v1
        a2 = a2 + v2 * v2
        a3 = a3 + v3 * v3
    v = ((a0 + a1) + a2) + a3
    if BW >= 512:
        v = _halve(v, 256)
    if BW >= 256:
        v = _halve(v, 128)
    if BW >= 128:
        v = _halve(v, 64)
    if BW >= 64:
        v = _halve(v, 32)
    v = _halve(v, 16)
    v = _halve(v, 8)
    v = _halve(v, 4)
    v = _halve(v, 2)
    v = _halve(v, 1)
    return tl.sum(v, axis=0) * inv_n     # one element: the sum is the value itself


@triton.jit
def _rms_tree_kernel(x_ptr, w_ptr, out_ptr, N, eps, inv_n, x_stride, out_stride, ms_ptr,
                     BW: tl.constexpr, K: tl.constexpr, STORE_MS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = x_ptr + row * x_stride
    ms = _tree_mean_sq(base, inv_n, BW, K)
    if STORE_MS:
        tl.store(ms_ptr + row, ms)
    r = libdevice.rsqrt(libdevice.add_rn(ms, eps))
    offs = tl.arange(0, BW * 4 * K)
    x = tl.load(base + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    y = libdevice.mul_rn(w, libdevice.mul_rn(x, r))
    tl.store(out_ptr + row * out_stride + offs, y.to(out_ptr.dtype.element_ty))


def _torch_mean_block_width(rows, n):
    """ATen's block width for a contiguous FP32 [rows, n] last-dim mean, or None
    when that reduction is not the single-block vectorized form emulated here."""
    if n % 4 or n < 128:
        return None                      # ATen vectorizes the input from dim0 >= 128
    dim0, dim1 = n // 4, rows
    mnt = 512

    def last_pow2(v):
        return 1 << (int(v).bit_length() - 1)

    d0 = last_pow2(dim0) if dim0 < mnt else mnt
    d1 = last_pow2(dim1) if dim1 < mnt else mnt
    bw = min(d0, 32)
    bh = min(d1, mnt // bw)
    bw = min(d0, mnt // bh)
    per_thread = -(-n // bw)
    if per_thread >= bh * 16 or per_thread >= 256:
        return None                      # inter-warp / multi-block split: not emulated
    if bw < 32 or n % (4 * bw):
        return None
    k = n // (4 * bw)
    if k & (k - 1):
        return None                      # the tail's arange needs a power-of-two width
    return bw


@triton.jit
def _latent_prep_kernel(kv_ptr, w_ptr, pos_ptr, inv_ptr, out_ptr, kv_stride, eps, inv_n,
                        BW: tl.constexpr, K: tl.constexpr, ROPE: tl.constexpr):
    """Round 15: the MLA latent row in one launch — `rms_norm(kv[:, :N])` (the
    tree kernel's expressions) and the rope of `kv[:, N:N + ROPE]` (the rope
    kernel's expressions) written side by side."""
    row = tl.program_id(0).to(tl.int64)
    base = kv_ptr + row * kv_stride
    N: tl.constexpr = 4 * BW * K
    ms = _tree_mean_sq(base, inv_n, BW, K)
    r = libdevice.rsqrt(libdevice.add_rn(ms, eps))
    offs = tl.arange(0, N)
    x = tl.load(base + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    y = libdevice.mul_rn(w, libdevice.mul_rn(x, r))
    tl.store(out_ptr + row * (N + ROPE) + offs, y.to(out_ptr.dtype.element_ty))
    j = tl.arange(0, ROPE)
    xr = tl.load(base + N + j)
    xf = xr.to(tl.float32)
    ev, od = tl.split(tl.reshape(xf, [ROPE // 2, 2]))
    swapped = tl.reshape(tl.join(od, ev), [ROPE])
    even = (j % 2) == 0
    pos = tl.load(pos_ptr + row).to(tl.float32)
    inv = tl.load(inv_ptr + j // 2)
    angle = libdevice.mul_rn(pos, inv)
    other = tl.where(even, -swapped, swapped)
    rr = libdevice.add_rn(libdevice.mul_rn(xf, libdevice.cos(angle)),
                          libdevice.mul_rn(other, libdevice.sin(angle)))
    tl.store(out_ptr + row * (N + ROPE) + N + j, rr.to(xr.dtype).to(out_ptr.dtype.element_ty))


@triton.jit
def _latent_prep_rows_kernel(kv_ptr, w_ptr, pos_ptr, inv_ptr, out_ptr, kv_stride, eps,
                             N: tl.constexpr, ROPE: tl.constexpr, BLOCK_N: tl.constexpr):
    """Fused latent row (`rms_norm_rows` + interleaved RoPE) for any row count."""
    row = tl.program_id(0).to(tl.int64)
    base = kv_ptr + row * kv_stride
    offs = tl.arange(0, BLOCK_N)
    live = offs < N
    x = tl.load(base + offs, mask=live, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / N
    r = libdevice.rsqrt(libdevice.add_rn(ms, eps))
    w = tl.load(w_ptr + offs, mask=live, other=0.0).to(tl.float32)
    y = libdevice.mul_rn(w, libdevice.mul_rn(x, r))
    tl.store(out_ptr + row * (N + ROPE) + offs, y.to(out_ptr.dtype.element_ty), mask=live)
    j = tl.arange(0, ROPE)
    xr = tl.load(base + N + j)
    xf = xr.to(tl.float32)
    ev, od = tl.split(tl.reshape(xf, [ROPE // 2, 2]))
    swapped = tl.reshape(tl.join(od, ev), [ROPE])
    even = (j % 2) == 0
    pos = tl.load(pos_ptr + row).to(tl.float32)
    inv = tl.load(inv_ptr + j // 2)
    angle = libdevice.mul_rn(pos, inv)
    other = tl.where(even, -swapped, swapped)
    rr = libdevice.add_rn(libdevice.mul_rn(xf, libdevice.cos(angle)),
                          libdevice.mul_rn(other, libdevice.sin(angle)))
    tl.store(out_ptr + row * (N + ROPE) + N + j, rr.to(xr.dtype).to(out_ptr.dtype.element_ty))


def latent_prep(kv_raw, weight, eps, positions, *, lora, rope_dim, theta):
    """`cat(rms_norm(kv_raw[:, :lora]), rope(kv_raw[:, lora:lora + rope_dim]))`
    in one launch across all row counts, or None when not that shape."""
    rows = int(kv_raw.shape[0]) if kv_raw.dim() == 2 else -1
    lora_i, rope_i = int(lora), int(rope_dim)
    if (rows < 1 or kv_raw.stride(-1) != 1 or int(kv_raw.shape[1]) != lora_i + rope_i
            or rope_i & (rope_i - 1) or int(positions.numel()) != rows):
        return None
    from .runtime import SWITCHES

    out = torch.empty((rows, lora_i + rope_i), dtype=kv_raw.dtype, device=kv_raw.device)
    inv = _inv_freq(rope_i, theta, kv_raw.device)
    if rows <= 4 and SWITCHES.get("rms_tree") == "on":
        bw = _torch_mean_block_width(rows, lora_i)
        if bw is not None:
            _latent_prep_kernel[(rows,)](kv_raw, weight.contiguous(), positions.reshape(-1),
                                         inv, out, kv_raw.stride(0), float(eps),
                                         _mean_factor(rows, lora_i), BW=bw,
                                         K=lora_i // (4 * bw), ROPE=rope_i, num_warps=4,
                                         enable_fp_fusion=False)
            return out
    if lora_i <= 8192 and SWITCHES.get("rms_rows") == "on":
        block_n = triton.next_power_of_2(lora_i)
        _latent_prep_rows_kernel[(rows,)](kv_raw, weight.contiguous(), positions.reshape(-1),
                                          inv, out, kv_raw.stride(0), float(eps),
                                          N=lora_i, ROPE=rope_i, BLOCK_N=block_n,
                                          num_warps=8 if block_n >= 4096 else 4,
                                          enable_fp_fusion=False)
        return out
    return None


# --------------------------------------------------------------------------
# Round 15 (numerics class): the W_UV expansion of the folded attention output
# and the sigmoid gate in ONE launch for the decode family: per (row, head,
# 32 value columns) the BF16 output row and W_UV rows are widened (exact),
# their products (exact in FP32) summed in FP32 (Triton's order, not cuBLAS
# SGEMM's), rounded once to BF16 (= the einsum's `.to(bf16)`), then gated with
# torch's sigmoid / product rounding (exact; libdevice without FTZ). Replaces
# out.float(), the per-step FP32 copy of the W_UV shard, the GEMM, the cast
# and the gate kernel. Optional HAS_SINK fuses PreparedSinkFold's exact
# FP64->BF16 scaling (`out *= sigmoid(lse_e - sink).to(bf16)`) inline.
# --------------------------------------------------------------------------
_LN2_F64 = math.log(2.0)


@triton.jit
def _expand_gate_kernel(o_ptr, w_ptr, g_ptr, lse_ptr, sink_ptr, out_ptr, HEADS, V, D,
                        o_sr, o_sh, w_sh, w_sv, g_stride, lse_sr, lse_sh,
                        BLOCK_V: tl.constexpr, BLOCK_D: tl.constexpr,
                        HAS_SINK: tl.constexpr, LN2_F64: tl.constexpr):
    rh = tl.program_id(0)
    vb = tl.program_id(1)
    r = (rh // HEADS).to(tl.int64)
    h = rh % HEADS
    d = tl.arange(0, BLOCK_D)
    v = vb * BLOCK_V + tl.arange(0, BLOCK_V)
    o = tl.load(o_ptr + r * o_sr + h * o_sh + d, mask=d < D, other=0.0).to(tl.float32)
    if HAS_SINK:
        lse_val = tl.load(lse_ptr + r * lse_sr + h * lse_sh).to(tl.float64)
        sink_val = tl.load(sink_ptr + h).to(tl.float64)
        lse_e = lse_val * LN2_F64
        factor64 = 1.0 / (1.0 + tl.exp(-(lse_e - sink_val)))
        factor_o = factor64.to(tl.bfloat16).to(tl.float32)
        o = (o * factor_o).to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + h.to(tl.int64) * w_sh + v[:, None].to(tl.int64) * w_sv + d[None, :],
                mask=(v[:, None] < V) & (d[None, :] < D), other=0.0).to(tl.float32)
    e = tl.sum(w * o[None, :], axis=1).to(tl.bfloat16).to(tl.float32)
    col = h * V + v
    g = tl.load(g_ptr + r * g_stride + col, mask=v < V, other=0.0).to(tl.float32)
    s = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + r * (HEADS * V) + col, libdevice.mul_rn(e, s).to(tl.bfloat16), mask=v < V)


@triton.jit
def _expand_gate_tc_kernel(
    o_ptr, w_ptr, g_ptr, lse_ptr, sink_ptr, out_ptr,
    M, HEADS, V: tl.constexpr, D: tl.constexpr,
    o_sr, o_sh, w_sh, w_sv, g_stride, lse_sr, lse_sh,
    BLOCK_M: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_SINK: tl.constexpr, LN2_F64: tl.constexpr,
):
    """Tensor-core W_UV expansion + optional sink fold + sigmoid gate, reading
    W_UV once across all M rows instead of reloading per row."""
    vb = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    rows = tl.arange(0, BLOCK_M)
    rmask = rows < M
    v = vb * BLOCK_V + tl.arange(0, BLOCK_V)

    if HAS_SINK:
        lse_val = tl.load(
            lse_ptr + rows.to(tl.int64) * lse_sr + h * lse_sh, mask=rmask, other=0.0).to(tl.float64)
        sink_val = tl.load(sink_ptr + h).to(tl.float64)
        lse_e = lse_val * LN2_F64
        factor64 = 1.0 / (1.0 + tl.exp(-(lse_e - sink_val)))
        factor_o = factor64.to(tl.bfloat16).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_V), dtype=tl.float32)
    for k0 in tl.static_range(0, D, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        o_tile = tl.load(
            o_ptr + rows[:, None].to(tl.int64) * o_sr + h * o_sh + ks[None, :],
            mask=rmask[:, None], other=0.0)
        if HAS_SINK:
            o_tile = (o_tile.to(tl.float32) * factor_o[:, None]).to(tl.bfloat16)
        w_tile = tl.load(w_ptr + h * w_sh + v[None, :].to(tl.int64) * w_sv + ks[:, None])
        acc += tl.dot(o_tile, w_tile, out_dtype=tl.float32)

    e = acc.to(tl.bfloat16).to(tl.float32)
    col = h * V + v
    g = tl.load(
        g_ptr + rows[:, None].to(tl.int64) * g_stride + col[None, :],
        mask=rmask[:, None], other=0.0).to(tl.float32)
    s = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(
        out_ptr + rows[:, None].to(tl.int64) * (HEADS * V) + col[None, :],
        libdevice.mul_rn(e, s).to(tl.bfloat16), mask=rmask[:, None])


def expand_gate(out, wuv, gate_raw, *, block_v=32, lse=None, sink=None):
    """`(einsum("rhd,hvd->rhv", out.float(), wuv.float()).to(bf16) * sigmoid(gate)).reshape(rows, -1)`
    up to the expansion's FP32 summation order, for BF16 operands; None if not that shape.
    When `lse` ([rows, heads] FP32 base-2) and `sink` ([heads] FP32) are passed,
    fuses `PreparedSinkFold`'s exact FP64->BF16 scaling inline (bit-exact)."""
    if out.dim() != 3 or wuv.dim() != 3 or out.dtype != torch.bfloat16 or wuv.dtype != torch.bfloat16:
        return None
    rows, heads, D = (int(v) for v in out.shape)
    V = int(wuv.shape[1])
    if (int(wuv.shape[0]) != heads or int(wuv.shape[2]) != D or wuv.stride(2) != 1
            or out.stride(2) != 1 or D & (D - 1) or rows < 1 or rows > 32):
        return None
    g = gate_raw.reshape(rows, -1)
    if int(g.shape[1]) != heads * V or g.stride(-1) != 1 or g.dtype != torch.bfloat16:
        return None
    has_sink = lse is not None
    if has_sink:
        if (sink is None or lse.dim() != 2 or tuple(lse.shape) != (rows, heads)
                or lse.dtype != torch.float32 or int(sink.numel()) != heads):
            return None
        sink_f32 = sink.reshape(-1) if sink.dtype == torch.float32 else sink.reshape(-1).float()
        if not sink_f32.is_contiguous():
            sink_f32 = sink_f32.contiguous()
        lse_arg, sink_arg = lse, sink_f32
        lse_sr, lse_sh = int(lse.stride(0)), int(lse.stride(1))
    else:
        lse_arg, sink_arg = out, out
        lse_sr, lse_sh = 0, 0
    flat = torch.empty((rows, heads * V), dtype=torch.bfloat16, device=out.device)
    if rows >= 4 and V % 64 == 0 and D % 128 == 0:
        if rows <= 16:
            bm, bv, bk, nw, ns = 16, (64 if rows >= 12 else 32), 128, (8 if rows >= 12 else 4), 3
        else:
            bm, bv, bk, nw, ns = 32, 32, 64, 4, 2
        _expand_gate_tc_kernel[(V // bv, heads)](
            out, wuv, g, lse_arg, sink_arg, flat,
            rows, heads, V, D,
            out.stride(0), out.stride(1), wuv.stride(0), wuv.stride(1), g.stride(0),
            lse_sr, lse_sh,
            BLOCK_M=bm, BLOCK_V=bv, BLOCK_K=bk, HAS_SINK=has_sink, LN2_F64=_LN2_F64,
            num_warps=nw, num_stages=ns, enable_reflect_ftz=False)
        return flat
    _expand_gate_kernel[(rows * heads, triton.cdiv(V, block_v))](
        out, wuv, g, lse_arg, sink_arg, flat, heads, V, D,
        out.stride(0), out.stride(1), wuv.stride(0), wuv.stride(1), g.stride(0),
        lse_sr, lse_sh,
        BLOCK_V=block_v, BLOCK_D=D, HAS_SINK=has_sink, LN2_F64=_LN2_F64,
        num_warps=4, enable_reflect_ftz=False)
    return flat


# --------------------------------------------------------------------------
# Round 16 (numerics class): the lightning indexer's scores for the decode
# family in two launches. (1) index weights `((x @ Wp^T) * a) * b` with FP32
# sums; (2) per (row, key block): keys widened in registers, the 32-head query
# against them as a BF16 tensor-core dot (the query is BF16-exact: exact
# products, FP32 accumulation), relu, the head-weighted sum, the causal mask. Replaces the x / key casts, the weights GEMV, two scalings, the score
# SGEMM + its split-K reduce, relu, the head-sum GEMV and the mask. The
# products are FP32 as before; only summation orders differ (cuBLAS -> Triton).
# --------------------------------------------------------------------------
@triton.jit
def _index_weights_kernel(x_ptr, w_ptr, out_ptr, K, x_stride, a, b, H, BLOCK_K: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        kin = kk < K
        xv = tl.load(x_ptr + r * x_stride + kk, mask=kin, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + h.to(tl.int64) * K + kk, mask=kin, other=0.0)
        acc += wv * xv
    tl.store(out_ptr + r * H + h, (tl.sum(acc, axis=0) * a) * b)


@triton.jit
def _index_scores_kernel(q_ptr, wt_ptr, key_ptr, owned_ptr, out_ptr, width, out_stride, base_ptr,
                         H: tl.constexpr, D: tl.constexpr, BLOCK_W: tl.constexpr,
                         PER_ROW_BASE: tl.constexpr):
    # The rotated query is BF16-exact (the BF16 rope output widened) and the keys
    # are BF16, so the BF16 tensor-core dot forms exactly the FP32 GEMM's products;
    # its FP32 accumulation is the MMA's (logits within ~8e-7 of FP64 vs cuBLAS's
    # ~3.5e-7; 0 of 2,520 top-2048 selections changed at 16k / 64k). Rejected
    # forms: an IEEE-FP32 tl.dot spilled ~1 KB per thread (a spilling kernel grows
    # the driver's GPU-wide local-memory reservation: 0.93 GB less KV pool), a
    # per-head loop and CUDA-core rank-1 updates were latency-bound (22-37 us).
    r = tl.program_id(0).to(tl.int64)
    wb = tl.program_id(1)
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    w = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    q = tl.load(q_ptr + r * (H * D) + h[:, None] * D + d[None, :]).to(tl.bfloat16)
    if PER_ROW_BASE:
        # batched decode: query row r scores its own request row's key segment
        key_ptr += tl.load(base_ptr + r) * D
    owned = tl.load(owned_ptr + r)
    live = (w < width) & (w < owned)
    keys = tl.load(key_ptr + w[:, None].to(tl.int64) * D + d[None, :], mask=live[:, None],
                   other=0.0)
    prod = tl.maximum(tl.dot(q, tl.trans(keys)), 0.0)
    wt = tl.load(wt_ptr + r * H + h)
    logit = tl.sum(wt[:, None] * prod, axis=0)
    logit = tl.where(w < owned, logit, float("-inf"))
    tl.store(out_ptr + r * out_stride + w, logit, mask=w < width)


@triton.jit
def _index_scores_prefill_kernel(q_ptr, wt_ptr, key_ptr, owned_ptr, out_ptr, width, out_stride,
                                 H: tl.constexpr, D: tl.constexpr, BLOCK_W: tl.constexpr,
                                 STEPS: tl.constexpr):
    """Fused prefill indexer scores: eliminates the [block_rows, 32, width] FP32
    HBM intermediate completely, reuses each row's query tile across STEPS key
    blocks, and skips causal blocks past `owned`."""
    r = tl.program_id(0).to(tl.int64)
    wb_chunk = tl.program_id(1)
    w_chunk0 = wb_chunk * (STEPS * BLOCK_W)
    owned = tl.load(owned_ptr + r)
    out_row = out_ptr + r * out_stride
    if w_chunk0 >= owned:
        neg_inf = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        for s in tl.static_range(STEPS):
            w = w_chunk0 + s * BLOCK_W + tl.arange(0, BLOCK_W)
            tl.store(out_row + w, neg_inf, mask=w < width)
        return
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    q = tl.load(q_ptr + r * (H * D) + h[:, None] * D + d[None, :]).to(tl.bfloat16)
    wt = tl.load(wt_ptr + r * H + h)
    for s in tl.static_range(STEPS):
        w0 = w_chunk0 + s * BLOCK_W
        w = w0 + tl.arange(0, BLOCK_W)
        if w0 >= owned:
            tl.store(out_row + w, tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32),
                     mask=w < width)
        elif w0 < width:
            live = (w < width) & (w < owned)
            keys = tl.load(key_ptr + w[:, None].to(tl.int64) * D + d[None, :],
                           mask=live[:, None], other=0.0)
            prod = tl.maximum(tl.dot(q, tl.trans(keys)), 0.0)
            logit = tl.sum(wt[:, None] * prod, axis=0)
            logit = tl.where(w < owned, logit, float("-inf"))
            tl.store(out_row + w, logit, mask=w < width)


@triton.jit
def _index_scores_prefill_mr_kernel(
    q_ptr, wt_ptr, key_ptr, owned_ptr, out_ptr, rows, width, out_stride,
    R_TILE: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK_W: tl.constexpr,
    STEPS: tl.constexpr,
):
    """Multi-row key-reusing prefill indexer kernel: loads each key block once
    for `R_TILE` query rows (bit-identical to `_index_scores_prefill_kernel`)."""
    rb = tl.program_id(0).to(tl.int64)
    wb_chunk = tl.program_id(1)
    r0 = rb * R_TILE
    w_chunk0 = wb_chunk * (STEPS * BLOCK_W)
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    max_owned = tl.full((), 0, dtype=tl.int64)
    for dr in tl.static_range(R_TILE):
        rr = r0 + dr
        if rr < rows:
            ov = tl.load(owned_ptr + rr)
            max_owned = tl.maximum(max_owned, ov)
    if w_chunk0 >= max_owned:
        neg_inf = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        for s in tl.static_range(STEPS):
            w = w_chunk0 + s * BLOCK_W + tl.arange(0, BLOCK_W)
            wm = w < width
            for dr in tl.static_range(R_TILE):
                rr = r0 + dr
                if rr < rows:
                    tl.store(out_ptr + rr * out_stride + w, neg_inf, mask=wm)
        return
    for s in tl.static_range(STEPS):
        w0 = w_chunk0 + s * BLOCK_W
        if w0 < width:
            w = w0 + tl.arange(0, BLOCK_W)
            wm = w < width
            if w0 >= max_owned:
                neg_inf = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
                for dr in tl.static_range(R_TILE):
                    rr = r0 + dr
                    if rr < rows:
                        tl.store(out_ptr + rr * out_stride + w, neg_inf, mask=wm)
            else:
                live_any = wm & (w < max_owned)
                keys = tl.load(key_ptr + w[:, None].to(tl.int64) * D + d[None, :],
                               mask=live_any[:, None], other=0.0)
                kt = tl.trans(keys)
                for dr in tl.static_range(R_TILE):
                    rr = r0 + dr
                    if rr < rows:
                        owned_r = tl.load(owned_ptr + rr)
                        q_r = tl.load(q_ptr + rr * (H * D) + h[:, None] * D + d[None, :]).to(tl.bfloat16)
                        wt_r = tl.load(wt_ptr + rr * H + h)
                        prod = tl.maximum(tl.dot(q_r, kt), 0.0)
                        logit = tl.sum(wt_r[:, None] * prod, axis=0)
                        logit = tl.where(w < owned_r, logit, float("-inf"))
                        tl.store(out_ptr + rr * out_stride + w, logit, mask=wm)


def index_scores_fused(q, x, weights_proj, key_rows, owned, *, width, scale_a, scale_b,
                       block_w=None, bases=None):
    """The masked indexer logits [rows, width] FP32 from the BF16 or FP32
    rotated query [rows, H, D], the layer input x [rows, K] (BF16), the FP32
    weights_proj [H, K], the row's key segment key_rows [>= width, D] (BF16,
    contiguous) and the owned key counts [rows] (int64); None when not that
    shape. `bases` [rows] (int64): each query row's first key slot inside
    `key_rows` (query rows of different request rows); None: every row reads
    from slot 0."""
    if block_w is None:
        block_w = 128 if int(width) >= 512 else 64
    if q.dim() != 3 or q.dtype not in (torch.float32, torch.bfloat16) or not q.is_contiguous():
        return None
    rows, H, D = (int(v) for v in q.shape)
    if (rows < 1 or rows > 64 or H & (H - 1) or D & (D - 1) or H < 16 or D < 16
            or weights_proj.dtype != torch.float32 or not weights_proj.is_contiguous()
            or int(weights_proj.shape[0]) != H or key_rows.stride(-1) != 1 or key_rows.dtype != torch.bfloat16
            or int(key_rows.stride(0)) != D or int(owned.numel()) != rows or x.stride(-1) != 1):
        return None
    K = int(weights_proj.shape[1])
    wt = torch.empty((rows, H), dtype=torch.float32, device=q.device)
    _index_weights_kernel[(rows, H)](x, weights_proj, wt, K, x.stride(0), float(scale_a), float(scale_b),
                                     H, BLOCK_K=1024, num_warps=4)
    out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if width:
        per_row = bases is not None
        _index_scores_kernel[(rows, triton.cdiv(width, block_w))](
            q, wt, key_rows, owned.reshape(-1), out, width, width,
            bases.reshape(-1) if per_row else owned, H=H, D=D, BLOCK_W=block_w,
            PER_ROW_BASE=per_row, num_warps=4)
    return out


_PREFILL_SCORE_BUFS = {}
_PREFILL_SCORE_MIN_FLOATS = 32 << 20  # 128 MiB per stream (covers 2048x16384 and all sliced >128k blocks)


def index_scores_prefill_fused(q, x, weights_proj, key_rows, owned, *, width, scale_a, scale_b,
                               block_w=None, steps=16):
    """Fused prefill indexer logits [rows, width] FP32 for rows > 64 (single
    request row key segment). Exact BF16xBF16->FP32 products (cuBLAS FP32
    weights_proj GEMM + register-fused ReLU/head-sum/causal-mask)."""
    if q.dim() != 3 or q.dtype not in (torch.float32, torch.bfloat16) or not q.is_contiguous():
        return None
    rows, H, D = (int(v) for v in q.shape)
    if (rows < 1 or H & (H - 1) or D & (D - 1) or H < 16 or D < 16
            or weights_proj.dtype != torch.float32 or not weights_proj.is_contiguous()
            or int(weights_proj.shape[0]) != H or key_rows.stride(-1) != 1
            or key_rows.dtype != torch.bfloat16 or int(key_rows.stride(0)) != D
            or int(owned.numel()) != rows):
        return None
    wt = ((x.float() @ weights_proj.T) * float(scale_a)) * float(scale_b)
    if not wt.is_contiguous():
        wt = wt.contiguous()
    need = rows * width
    if q.is_cuda and need > 0 and not torch.cuda.is_current_stream_capturing():
        # Reuse one fixed 128 MiB FP32 buffer per (device, CUDA stream) so
        # growing prefill widths (4k -> 1M) never fragment CUDACachingAllocator
        # into dozens of un-reusable variable-width segments across layers.
        key = (q.device, int(torch.cuda.current_stream(q.device).cuda_stream))
        buf = _PREFILL_SCORE_BUFS.get(key)
        if buf is None or int(buf.numel()) < need:
            cap = max(need, _PREFILL_SCORE_MIN_FLOATS)
            buf = torch.empty((cap,), dtype=torch.float32, device=q.device)
            _PREFILL_SCORE_BUFS[key] = buf
        out = buf[:need].view(rows, width)
    else:
        out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if width:
        if block_w is None and rows >= 64 and width >= 512:
            r_tile, mr_bw, mr_steps = 8, 64, 4
            _index_scores_prefill_mr_kernel[(triton.cdiv(rows, r_tile), triton.cdiv(width, mr_bw * mr_steps))](
                q, wt, key_rows, owned.reshape(-1), out, rows, width, width,
                R_TILE=r_tile, H=H, D=D, BLOCK_W=mr_bw, STEPS=mr_steps, num_warps=4)
        else:
            eff_bw = (64 if int(width) > 8192 else 128) if block_w is None else block_w
            chunk_w = eff_bw * steps
            _index_scores_prefill_kernel[(rows, triton.cdiv(width, chunk_w))](
                q, wt, key_rows, owned.reshape(-1), out, width, width,
                H=H, D=D, BLOCK_W=eff_bw, STEPS=steps, num_warps=4)
    return out


_MEAN_FACTORS = {}


def _mean_factor(rows, n):
    """ATen's mean factor: static_cast<float>(num_outputs) / numel, an FP32 division."""
    key = (rows, n)
    value = _MEAN_FACTORS.get(key)
    if value is None:
        value = _MEAN_FACTORS[key] = float(torch.tensor(float(rows), dtype=torch.float32)
                                           / torch.tensor(float(rows * n), dtype=torch.float32))
    return value


def rms_norm_tree(x, weight, eps, out=None):
    """`rms_norm` in one launch when the decode-family shape's torch mean is the
    emulated tree; None otherwise (the caller falls back)."""
    N = int(x.shape[-1])
    flat = x.reshape(-1, N)
    rows = int(flat.shape[0])
    if not (1 <= rows <= 4) or flat.stride(-1) != 1 or not x.is_cuda:
        return None
    bw = _torch_mean_block_width(rows, N)
    if bw is None or not weight.is_contiguous():
        return None
    if out is None:
        target, out_stride = torch.empty((rows, N), dtype=x.dtype, device=x.device), N
    else:
        target, out_stride = out, _even_row_stride(out, tuple(x.shape), x.dtype)
    factor = _mean_factor(rows, N)
    # no FMA contraction: the square is rounded on its own (the square kernel's
    # store), then added (torch's reduce)
    _rms_tree_kernel[(rows,)](flat, weight, target, N, float(eps), factor, flat.stride(0), out_stride,
                              target, BW=bw, K=N // (4 * bw), STORE_MS=False, num_warps=4,
                              enable_fp_fusion=False)
    return target if out is not None else target.view(x.shape)


# --------------------------------------------------------------------------
# Round 15: the indexer key prep `rope(layer_norm(k.float()))` for the decode
# family's few rows in ONE launch (128-wide keys). Every statistic is ATen's
# own reduction tree: the mean (MeanOps, 4-wide vectors over 32 lanes, the
# shuffle fold 16..1, `* 1/128`) and the biased variance (WelfordOps, 2-wide
# vectors over 64 lanes: each lane combines its pair, then the shared fold 32
# and the shuffle fold 16..1). Every Welford combine joins equal counts, so
# its `nb / n` is exactly 0.5 and nvcc's FMA contraction cannot change a bit.
# The normalization, affine and rope are the torch ops' / rope kernel's own
# expressions (no contraction: launched with enable_fp_fusion=False).
# --------------------------------------------------------------------------
@triton.jit
def _welford_fold(mu, m2, nf, OFF: tl.constexpr):
    mu_lo, mu_hi = tl.split(tl.permute(tl.reshape(mu, [2, OFF]), [1, 0]))
    m2_lo, m2_hi = tl.split(tl.permute(tl.reshape(m2, [2, OFF]), [1, 0]))
    delta = mu_hi - mu_lo
    new_count = nf + nf
    nb = libdevice.div_rn(nf, new_count)
    return mu_lo + delta * nb, (m2_lo + m2_hi) + ((delta * delta) * nf) * nb, new_count


@triton.jit
def _index_key_prep_kernel(k_ptr, w_ptr, b_ptr, pos_ptr, inv_ptr, out_ptr, k_stride, eps, inv_n,
                           ROPE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = k_ptr + row * k_stride
    # mean: MeanOps over 4-wide vectors, 32 lanes
    t = tl.arange(0, 32)
    x0 = tl.load(base + 4 * t + 0).to(tl.float32)
    x1 = tl.load(base + 4 * t + 1).to(tl.float32)
    x2 = tl.load(base + 4 * t + 2).to(tl.float32)
    x3 = tl.load(base + 4 * t + 3).to(tl.float32)
    v = ((x0 + x1) + x2) + x3
    v = _halve(v, 16)
    v = _halve(v, 8)
    v = _halve(v, 4)
    v = _halve(v, 2)
    v = _halve(v, 1)
    mean = tl.sum(v, axis=0) * inv_n
    # biased variance: WelfordOps over 2-wide vectors, 64 lanes
    u = tl.arange(0, 64)
    e0 = tl.load(base + 2 * u + 0).to(tl.float32)
    e1 = tl.load(base + 2 * u + 1).to(tl.float32)
    d = e1 - e0
    mu = e0 + d * 0.5
    m2 = 0.0 + ((d * d) * 1.0) * 0.5          # (+0 + +0) + delta^2 * 1 * 0.5
    mu, m2, nf = _welford_fold(mu, m2, 2.0, 32)
    mu, m2, nf = _welford_fold(mu, m2, nf, 16)
    mu, m2, nf = _welford_fold(mu, m2, nf, 8)
    mu, m2, nf = _welford_fold(mu, m2, nf, 4)
    mu, m2, nf = _welford_fold(mu, m2, nf, 2)
    mu, m2, nf = _welford_fold(mu, m2, nf, 1)
    var = libdevice.div_rn(tl.sum(m2, axis=0), nf)
    # (xf - mean) * rsqrt(var + eps) * weight + bias
    c = tl.arange(0, 128)
    x = tl.load(base + c).to(tl.float32)
    r = libdevice.rsqrt(var + eps)
    y = (x - mean) * r
    y = y * tl.load(w_ptr + c) + tl.load(b_ptr + c)
    # interleaved rope on the last ROPE columns (the rope kernel's expressions)
    ev, od = tl.split(tl.reshape(y, [64, 2]))
    swapped = tl.reshape(tl.join(od, ev), [128])
    start = 128 - ROPE
    rot = c >= start
    jj = tl.where(rot, c - start, 0)
    even = (jj % 2) == 0
    p = tl.load(pos_ptr + row).to(tl.float32)
    inv = tl.load(inv_ptr + jj // 2, mask=rot, other=0.0)
    angle = libdevice.mul_rn(p, inv)
    cs = libdevice.cos(angle)
    sn = libdevice.sin(angle)
    other = tl.where(even, -swapped, swapped)
    rr = libdevice.add_rn(libdevice.mul_rn(y, cs), libdevice.mul_rn(other, sn))
    tl.store(out_ptr + row * 128 + c, tl.where(rot, rr, y))


def index_key_prep(k_raw, weight, bias, eps, positions, *, rope_dim, theta):
    """`rope_interleaved(layer_norm(k_raw.float(), weight, bias, eps), positions)`
    for <= 32 rows of 128-wide keys (FP32 out), or None when not that shape."""
    rows = int(k_raw.shape[0]) if k_raw.dim() == 2 else -1
    if (rows < 1 or rows > 32 or int(k_raw.shape[1]) != 128 or k_raw.stride(-1) != 1
            or int(rope_dim) != 64 or weight.dtype != torch.float32 or bias.dtype != torch.float32
            or int(positions.numel()) != rows):
        return None
    out = torch.empty((rows, 128), dtype=torch.float32, device=k_raw.device)
    inv = _inv_freq(int(rope_dim), theta, k_raw.device)
    _index_key_prep_kernel[(rows,)](k_raw, weight.contiguous(), bias.contiguous(),
                                    positions.reshape(-1), inv, out, k_raw.stride(0), float(eps),
                                    _mean_factor(rows, 128), ROPE=int(rope_dim), num_warps=1,
                                    enable_fp_fusion=False)
    return out


@triton.jit
def _merge_kernel(p_ptr, l_ptr, out_ptr, lse_ptr, HR, W, S: tl.constexpr, BLOCK_W: tl.constexpr):
    hr = tl.program_id(0)
    wb = tl.program_id(1)
    offs = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    live = offs < W
    peak = tl.load(l_ptr + hr).to(tl.float32)
    for s in tl.static_range(1, S):
        peak = tl.maximum(peak, tl.load(l_ptr + s * HR + hr).to(tl.float32))
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(0, S):
        w = libdevice.exp2(libdevice.sub_rn(tl.load(l_ptr + s * HR + hr).to(tl.float32), peak))
        total = libdevice.add_rn(total, w)
        p = tl.load(p_ptr + (s * HR + hr) * W + offs, mask=live, other=0.0).to(tl.float32)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(p, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    tl.store(out_ptr + hr * W + offs, out, mask=live)
    if wb == 0:
        lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
        tl.store(lse_ptr + hr, lse)


def merge_head_major(partials, lses):
    """`collectives._merge_head_major` in one kernel (same outputs, bitwise):
    `(out [heads, rows, width] FP32, lse [heads, rows])` from `partials`
    `[sources, heads, rows, width]` and base-2 `lses` `[sources, heads, rows]`."""
    S, H, R, W = (int(v) for v in partials.shape)
    p = partials.contiguous()
    lv = lses.contiguous()
    out = torch.empty((H, R, W), dtype=torch.float32, device=partials.device)
    lse = torch.empty((H, R), dtype=torch.float32, device=partials.device)
    block = min(1024, triton.next_power_of_2(max(W, 1)))
    _merge_kernel[(H * R, triton.cdiv(W, block))](p, lv, out, lse, H * R, W, S=S, BLOCK_W=block)
    return out, lse


@triton.jit
def _rms_tail_kernel(x_ptr, ms_ptr, w_ptr, out_ptr, N, eps, out_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    live = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=live, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=live, other=0.0).to(tl.float32)
    r = libdevice.rsqrt(libdevice.add_rn(tl.load(ms_ptr + row), eps))
    y = libdevice.mul_rn(w, libdevice.mul_rn(x, r))
    tl.store(out_ptr + row * out_stride + offs, y.to(out_ptr.dtype.element_ty), mask=live)


@triton.jit
def _square_f32_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + i, mask=i < N).to(tl.float32)
    tl.store(out_ptr + i, v * v, mask=i < N)


@triton.jit
def _rms_rows_kernel(x_ptr, w_ptr, out_ptr, N, eps, x_stride, out_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    live = offs < N
    x = tl.load(x_ptr + row * x_stride + offs, mask=live, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / N
    r = libdevice.rsqrt(libdevice.add_rn(ms, eps))
    w = tl.load(w_ptr + offs, mask=live, other=0.0).to(tl.float32)
    y = libdevice.mul_rn(w, libdevice.mul_rn(x, r))
    tl.store(out_ptr + row * out_stride + offs, y.to(out_ptr.dtype.element_ty), mask=live)


def rms_norm_rows(x, weight, eps, out=None):
    """c8 campaign L8: `rms_norm` over any row count in one launch — the mean of
    squares is an in-kernel FP32 tree sum (not torch's reduction order), the
    tail the same `(w * (x * rsqrt(ms + eps))).to(dtype)`. None when the row
    does not fit one block (the caller falls back)."""
    N = int(x.shape[-1])
    if N > 8192 or not x.is_cuda or not weight.is_contiguous():
        return None
    flat = x.reshape(-1, N)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    rows = int(flat.shape[0])
    if out is None:
        target, out_stride = torch.empty((rows, N), dtype=x.dtype, device=x.device), N
    else:
        target, out_stride = out, _even_row_stride(out, tuple(x.shape), x.dtype)
    if rows:
        block = triton.next_power_of_2(N)
        _rms_rows_kernel[(rows,)](flat, weight, target, N, float(eps), flat.stride(0), out_stride,
                                  BLOCK=block, num_warps=8 if block >= 4096 else 4)
    return target if out is not None else target.view(x.shape)


def rms_norm(x, weight, eps, out=None):
    """`attention.rms_norm` with the elementwise tail in one kernel (bitwise the
    same): the mean of squares stays torch's own reduction (its order), then
    `(w * (x * rsqrt(ms + eps))).to(x.dtype)` runs fused. `out` (round 15): a
    caller's evenly row-strided view of x's shape to write into."""
    N = int(x.shape[-1])
    if x.is_cuda and 1 <= x.numel() // max(N, 1) <= 4:
        from .runtime import SWITCHES

        if SWITCHES.get("rms_tree") == "on":
            done = rms_norm_tree(x if x.reshape(-1, N).stride(-1) == 1 else x.contiguous(),
                                 weight, eps, out=out)
            if done is not None:
                return done
    if x.is_cuda and x.numel() // max(N, 1) > 4:
        from .runtime import SWITCHES

        if SWITCHES.get("rms_rows") == "on":
            done = rms_norm_rows(x, weight, eps, out=out)
            if done is not None:
                return done
    flat = x.reshape(-1, N)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    if flat.is_cuda:
        sq = torch.empty(flat.shape, dtype=torch.float32, device=flat.device)
        n_el = int(flat.numel())
        if n_el:
            _square_f32_kernel[(triton.cdiv(n_el, 4096),)](flat, sq, n_el, BLOCK=4096)
        ms = sq.mean(-1)
    else:
        ms = flat.float().square().mean(-1)
    rows = int(flat.shape[0])
    if out is None:
        target, out_stride = torch.empty_like(flat), N
    else:
        target, out_stride = out, _even_row_stride(out, tuple(x.shape), x.dtype)
    if rows:
        block = min(2048, triton.next_power_of_2(N))
        _rms_tail_kernel[(rows, triton.cdiv(N, block))](flat, ms, weight.contiguous(), target, N,
                                                        float(eps), out_stride, BLOCK=block)
    return target if out is not None else target.view(x.shape)


# --------------------------------------------------------------------------
# consult18 P2: the iHC sublayer boundary (`run_post_pre`) for decode rows.
# b12x's `_ihc_post_pre_kernel` runs ONE program per token row: at one decode
# row one CTA streams the 786 KB FP32 `fn` and four 6144-wide passes (117.7 us
# per call, 155 calls = 18.3 ms of a 51.5 ms 16k decode step). The same math in
# three launches over (row, chunk) grids. Bit-identical by construction: every
# chunk's `tl.sum` is the original's (same BLOCK_K / BLOCK_D, same expression,
# same num_warps), and the chunk partials are accumulated in the original's
# sequential order from 0.0; the gates, RMS and stores are its expressions.
# --------------------------------------------------------------------------
@triton.jit
def _ihc_pp_chunks_kernel(x_ptr, residual_ptr, prev_post_ptr, fn_ptr, out_ptr, part_ptr,
                          H, K, NC, BLOCK_K: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    k = c * BLOCK_K
    offs = k + tl.arange(0, BLOCK_K)
    si = offs // H
    d = offs - si * H
    rv = tl.load(residual_ptr + t * K + offs).to(tl.float32)
    xv = tl.load(x_ptr + t * H + d).to(tl.float32)
    p = tl.load(prev_post_ptr + t * 4 + si)
    ob = (p * xv + rv).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + t * K + offs, ob.to(tl.bfloat16))
    base = part_ptr + (t * NC + c) * 9
    tl.store(base + 0, tl.sum(ob * ob))
    tl.store(base + 1, tl.sum(ob * tl.load(fn_ptr + 0 * K + offs).to(tl.float32)))
    tl.store(base + 2, tl.sum(ob * tl.load(fn_ptr + 1 * K + offs).to(tl.float32)))
    tl.store(base + 3, tl.sum(ob * tl.load(fn_ptr + 2 * K + offs).to(tl.float32)))
    tl.store(base + 4, tl.sum(ob * tl.load(fn_ptr + 3 * K + offs).to(tl.float32)))
    tl.store(base + 5, tl.sum(ob * tl.load(fn_ptr + 4 * K + offs).to(tl.float32)))
    tl.store(base + 6, tl.sum(ob * tl.load(fn_ptr + 5 * K + offs).to(tl.float32)))
    tl.store(base + 7, tl.sum(ob * tl.load(fn_ptr + 6 * K + offs).to(tl.float32)))
    tl.store(base + 8, tl.sum(ob * tl.load(fn_ptr + 7 * K + offs).to(tl.float32)))


@triton.jit
def _ihc_pp_chunks_rows_kernel(x_ptr, residual_ptr, prev_post_ptr, fn_ptr, out_ptr, part_ptr,
                               H, K, NC, ROWS, BLOCK_K: tl.constexpr, R: tl.constexpr):
    """`_ihc_pp_chunks_kernel` for R rows of one chunk per program: the chunk's
    eight `fn` vectors are loaded once instead of once per row (32 KB per row at
    BLOCK_K 1,024); each row's sums are the same 1-D reductions — the same bits."""
    t0 = tl.program_id(0).to(tl.int64) * R
    c = tl.program_id(1)
    k = c * BLOCK_K
    offs = k + tl.arange(0, BLOCK_K)
    si = offs // H
    d = offs - si * H
    f0 = tl.load(fn_ptr + 0 * K + offs).to(tl.float32)
    f1 = tl.load(fn_ptr + 1 * K + offs).to(tl.float32)
    f2 = tl.load(fn_ptr + 2 * K + offs).to(tl.float32)
    f3 = tl.load(fn_ptr + 3 * K + offs).to(tl.float32)
    f4 = tl.load(fn_ptr + 4 * K + offs).to(tl.float32)
    f5 = tl.load(fn_ptr + 5 * K + offs).to(tl.float32)
    f6 = tl.load(fn_ptr + 6 * K + offs).to(tl.float32)
    f7 = tl.load(fn_ptr + 7 * K + offs).to(tl.float32)
    for r in tl.static_range(R):
        t = t0 + r
        if t < ROWS:
            rv = tl.load(residual_ptr + t * K + offs).to(tl.float32)
            xv = tl.load(x_ptr + t * H + d).to(tl.float32)
            p = tl.load(prev_post_ptr + t * 4 + si)
            ob = (p * xv + rv).to(tl.bfloat16).to(tl.float32)
            tl.store(out_ptr + t * K + offs, ob.to(tl.bfloat16))
            base = part_ptr + (t * NC + c) * 9
            tl.store(base + 0, tl.sum(ob * ob))
            tl.store(base + 1, tl.sum(ob * f0))
            tl.store(base + 2, tl.sum(ob * f1))
            tl.store(base + 3, tl.sum(ob * f2))
            tl.store(base + 4, tl.sum(ob * f3))
            tl.store(base + 5, tl.sum(ob * f4))
            tl.store(base + 6, tl.sum(ob * f5))
            tl.store(base + 7, tl.sum(ob * f6))
            tl.store(base + 8, tl.sum(ob * f7))


@triton.jit
def _ihc_pp_gates(part_ptr, scale_ptr, base_ptr, t, K, NC, magnitude, hc_eps, norm_eps):
    sq = 0.0
    a0 = 0.0
    a1 = 0.0
    a2 = 0.0
    a3 = 0.0
    a4 = 0.0
    a5 = 0.0
    a6 = 0.0
    a7 = 0.0
    for c in range(0, NC):
        base = part_ptr + (t * NC + c) * 9
        sq += tl.load(base + 0)
        a0 += tl.load(base + 1)
        a1 += tl.load(base + 2)
        a2 += tl.load(base + 3)
        a3 += tl.load(base + 4)
        a4 += tl.load(base + 5)
        a5 += tl.load(base + 6)
        a6 += tl.load(base + 7)
        a7 += tl.load(base + 8)
    rms = tl.rsqrt(sq / K + norm_eps)
    s_pre = tl.load(scale_ptr + 0)
    s_post = tl.load(scale_ptr + 1)
    pre0 = tl.sigmoid((a0 * rms) * s_pre + tl.load(base_ptr + 0)) + hc_eps
    pre1 = tl.sigmoid((a1 * rms) * s_pre + tl.load(base_ptr + 1)) + hc_eps
    pre2 = tl.sigmoid((a2 * rms) * s_pre + tl.load(base_ptr + 2)) + hc_eps
    pre3 = tl.sigmoid((a3 * rms) * s_pre + tl.load(base_ptr + 3)) + hc_eps
    post0 = magnitude * tl.sigmoid((a4 * rms) * s_post + tl.load(base_ptr + 4)) + hc_eps
    post1 = magnitude * tl.sigmoid((a5 * rms) * s_post + tl.load(base_ptr + 5)) + hc_eps
    post2 = magnitude * tl.sigmoid((a6 * rms) * s_post + tl.load(base_ptr + 6)) + hc_eps
    post3 = magnitude * tl.sigmoid((a7 * rms) * s_post + tl.load(base_ptr + 7)) + hc_eps
    return pre0, pre1, pre2, pre3, post0, post1, post2, post3


@triton.jit
def _ihc_pp_gates_vec(part_ptr, scale_ptr, base_ptr, t, K, NC, magnitude, hc_eps, norm_eps,
                      NC_PAD: tl.constexpr):
    c = tl.arange(0, NC_PAD)
    m = c < NC
    base = part_ptr + (t * NC + c) * 9
    sq = tl.sum(tl.load(base + 0, mask=m, other=0.0))
    a0 = tl.sum(tl.load(base + 1, mask=m, other=0.0))
    a1 = tl.sum(tl.load(base + 2, mask=m, other=0.0))
    a2 = tl.sum(tl.load(base + 3, mask=m, other=0.0))
    a3 = tl.sum(tl.load(base + 4, mask=m, other=0.0))
    a4 = tl.sum(tl.load(base + 5, mask=m, other=0.0))
    a5 = tl.sum(tl.load(base + 6, mask=m, other=0.0))
    a6 = tl.sum(tl.load(base + 7, mask=m, other=0.0))
    a7 = tl.sum(tl.load(base + 8, mask=m, other=0.0))
    rms = tl.rsqrt(sq / K + norm_eps)
    s_pre = tl.load(scale_ptr + 0)
    s_post = tl.load(scale_ptr + 1)
    pre0 = tl.sigmoid((a0 * rms) * s_pre + tl.load(base_ptr + 0)) + hc_eps
    pre1 = tl.sigmoid((a1 * rms) * s_pre + tl.load(base_ptr + 1)) + hc_eps
    pre2 = tl.sigmoid((a2 * rms) * s_pre + tl.load(base_ptr + 2)) + hc_eps
    pre3 = tl.sigmoid((a3 * rms) * s_pre + tl.load(base_ptr + 3)) + hc_eps
    post0 = magnitude * tl.sigmoid((a4 * rms) * s_post + tl.load(base_ptr + 4)) + hc_eps
    post1 = magnitude * tl.sigmoid((a5 * rms) * s_post + tl.load(base_ptr + 5)) + hc_eps
    post2 = magnitude * tl.sigmoid((a6 * rms) * s_post + tl.load(base_ptr + 6)) + hc_eps
    post3 = magnitude * tl.sigmoid((a7 * rms) * s_post + tl.load(base_ptr + 7)) + hc_eps
    return pre0, pre1, pre2, pre3, post0, post1, post2, post3


@triton.jit
def _ihc_pp_collapse_kernel(part_ptr, scale_ptr, base_ptr, out_ptr, post_ptr, y_ptr, sqy_ptr,
                            H, K, NC, ND, magnitude, hc_eps, norm_eps,
                            BLOCK_D: tl.constexpr, FUSE_NORM: tl.constexpr,
                            NC_PAD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    pre0, pre1, pre2, pre3, post0, post1, post2, post3 = _ihc_pp_gates_vec(
        part_ptr, scale_ptr, base_ptr, t, K, NC, magnitude, hc_eps, norm_eps, NC_PAD)
    if j == 0:
        tl.store(post_ptr + t * 4 + 0, post0)
        tl.store(post_ptr + t * 4 + 1, post1)
        tl.store(post_ptr + t * 4 + 2, post2)
        tl.store(post_ptr + t * 4 + 3, post3)
    offs = j * BLOCK_D + tl.arange(0, BLOCK_D)
    o0 = tl.load(out_ptr + t * K + 0 * H + offs).to(tl.float32)
    o1 = tl.load(out_ptr + t * K + 1 * H + offs).to(tl.float32)
    o2 = tl.load(out_ptr + t * K + 2 * H + offs).to(tl.float32)
    o3 = tl.load(out_ptr + t * K + 3 * H + offs).to(tl.float32)
    y = pre0 * o0 + pre1 * o1 + pre2 * o2 + pre3 * o3
    yb = y.to(tl.bfloat16)
    tl.store(y_ptr + t * H + offs, yb)
    if FUSE_NORM:
        yf = yb.to(tl.float32)
        tl.store(sqy_ptr + t * ND + j, tl.sum(yf * yf))


@triton.jit
def _ihc_pp_norm_fast_kernel(y_ptr, sqy_ptr, norm_weight_ptr, H, ND, layernorm_eps,
                             BLOCK_D: tl.constexpr, ND_PAD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    idx = tl.arange(0, ND_PAD)
    sqy = tl.sum(tl.load(sqy_ptr + t * ND + idx, mask=idx < ND, other=0.0))
    rmsy = tl.rsqrt(sqy / H + layernorm_eps)
    offs = j * BLOCK_D + tl.arange(0, BLOCK_D)
    yb = tl.load(y_ptr + t * H + offs).to(tl.float32)
    tl.store(y_ptr + t * H + offs, (yb * rmsy * tl.load(norm_weight_ptr + offs)).to(tl.bfloat16))


@triton.jit
def _ihc_pp_y_block(out_ptr, t, K, H, offs, pre0, pre1, pre2, pre3):
    o0 = tl.load(out_ptr + t * K + 0 * H + offs).to(tl.float32)
    o1 = tl.load(out_ptr + t * K + 1 * H + offs).to(tl.float32)
    o2 = tl.load(out_ptr + t * K + 2 * H + offs).to(tl.float32)
    o3 = tl.load(out_ptr + t * K + 3 * H + offs).to(tl.float32)
    y = pre0 * o0 + pre1 * o1 + pre2 * o2 + pre3 * o3
    return y.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ihc_pp_collapse_norm_kernel(part_ptr, scale_ptr, base_ptr, out_ptr, post_ptr, y_ptr,
                                 norm_weight_ptr, H, K, NC, magnitude, hc_eps, norm_eps,
                                 layernorm_eps, ND: tl.constexpr, BLOCK_D: tl.constexpr,
                                 NC_PAD: tl.constexpr):
    """Round 14 + vectorized gates: collapse + RMSNorm in one program per row."""
    t = tl.program_id(0).to(tl.int64)
    pre0, pre1, pre2, pre3, post0, post1, post2, post3 = _ihc_pp_gates_vec(
        part_ptr, scale_ptr, base_ptr, t, K, NC, magnitude, hc_eps, norm_eps, NC_PAD)
    tl.store(post_ptr + t * 4 + 0, post0)
    tl.store(post_ptr + t * 4 + 1, post1)
    tl.store(post_ptr + t * 4 + 2, post2)
    tl.store(post_ptr + t * 4 + 3, post3)
    sqy = 0.0
    for j in tl.static_range(ND):
        offs = j * BLOCK_D + tl.arange(0, BLOCK_D)
        yb = _ihc_pp_y_block(out_ptr, t, K, H, offs, pre0, pre1, pre2, pre3)
        tl.store(y_ptr + t * H + offs, yb.to(tl.bfloat16))
        sqy += tl.sum(yb * yb)
    rmsy = tl.rsqrt(sqy / H + layernorm_eps)
    tl.debug_barrier()
    for j in tl.static_range(ND):
        offs = j * BLOCK_D + tl.arange(0, BLOCK_D)
        yb = tl.load(y_ptr + t * H + offs).to(tl.float32)
        tl.store(y_ptr + t * H + offs, (yb * rmsy * tl.load(norm_weight_ptr + offs)).to(tl.bfloat16))


IHC_FUSE_MIN_ROWS = 512


def ihc_post_pre_split(x, residual, prev_post, fn, hc_scale, hc_base, *, magnitude, hc_eps,
                       norm_eps, norm_weight=None, layernorm_eps, block_k, block_d, num_warps):
    """`run_post_pre` (b12x iHC) over (row, chunk) grids: `(out_streams, post, y)`.
    Uses vectorized gate reduction and L2-cached `y` in the norm pass to avoid
    redundant gate/stream reads at decode row counts."""
    hidden = int(residual.shape[-1])
    k_all = 4 * hidden
    rows = residual.numel() // k_all
    outer = tuple(residual.shape[:-2])
    out = torch.empty_like(residual)
    post = torch.empty(outer + (4,), dtype=torch.float32, device=residual.device)
    y = torch.empty(outer + (hidden,), dtype=torch.bfloat16, device=residual.device)
    if prev_post.ndim == residual.ndim and prev_post.shape[-1] == 1:
        prev_post = prev_post.squeeze(-1)
    if rows < IHC_FUSE_MIN_ROWS and k_all % 1024 == 0 and block_k < 1024:
        block_k = 1024
    eff_warps = 2 if (16 <= rows < IHC_FUSE_MIN_ROWS and num_warps == 4) else num_warps
    nc, nd = k_all // block_k, hidden // block_d
    nc_pad = triton.next_power_of_2(nc)
    parts = torch.empty((rows, nc, 9), dtype=torch.float32, device=residual.device)
    from .runtime import SWITCHES

    per = 8 if rows >= 512 and SWITCHES.get("ihc_rows") == "8" else 1
    if per == 1 and 2 <= rows < 512 and SWITCHES.get("ihc_small") == "on":
        per = 2
    if per > 1:
        _ihc_pp_chunks_rows_kernel[(triton.cdiv(rows, per), nc)](
            x, residual, prev_post, fn, out, parts, hidden, k_all, nc, rows, BLOCK_K=block_k, R=per,
            num_warps=eff_warps)
    else:
        _ihc_pp_chunks_kernel[(rows, nc)](x, residual, prev_post, fn, out, parts, hidden, k_all, nc,
                                          BLOCK_K=block_k, num_warps=eff_warps)
    if norm_weight is not None and rows >= IHC_FUSE_MIN_ROWS and SWITCHES.get("ihc_fuse") == "on":
        _ihc_pp_collapse_norm_kernel[(rows,)](parts, hc_scale, hc_base, out, post, y, norm_weight,
                                              hidden, k_all, nc, float(magnitude), float(hc_eps),
                                              float(norm_eps), float(layernorm_eps), ND=nd,
                                              BLOCK_D=block_d, NC_PAD=nc_pad, num_warps=eff_warps)
        return out, post, y
    sqy = torch.empty((rows, nd), dtype=torch.float32, device=residual.device)
    _ihc_pp_collapse_kernel[(rows, nd)](parts, hc_scale, hc_base, out, post, y, sqy, hidden, k_all,
                                        nc, nd, float(magnitude), float(hc_eps), float(norm_eps),
                                        BLOCK_D=block_d, FUSE_NORM=norm_weight is not None,
                                        NC_PAD=nc_pad, num_warps=eff_warps)
    if norm_weight is not None:
        _ihc_pp_norm_fast_kernel[(rows, nd)](y, sqy, norm_weight, hidden, nd, float(layernorm_eps),
                                             BLOCK_D=block_d, ND_PAD=triton.next_power_of_2(nd),
                                             num_warps=eff_warps)
    return out, post, y


# --------------------------------------------------------------------------
# consult18 P2: the scores-only selection (collectives.scores_only_threshold +
# scores_only_flags + select_own_candidates, sync-free form) in ONE launch per
# row. Exact for candidate rows as `local_candidates` produces them — scores
# descending, tied scores in ascending position (torch.topk sorted: stable
# radix sort of the index-ordered gather), -inf / -1 padding last: then the
# selected set is a prefix (every key above the global k-th offered score,
# then the first `mine` keys of the tied plateau) and the final stable sort is
# the identity, so values[:n] / positions[:n] then -inf / -1 IS the reference
# output. The program also checks that ordering on device: a row that breaks
# it (or carries a NaN) raises the deferred flag, and the caller reruns the
# forward on the exact path — as for a saturated offer.
# --------------------------------------------------------------------------
@triton.jit
def _scores_only_select_kernel(offers_ptr, cand_ptr, pos_ptr, out_val_ptr, out_pos_ptr, flag_ptr,
                               sel_ptr, cnt_ptr, base_ptr, cap_ptr, LCAP,
                               WIDTH, TOPK, KIDX, RANK, OFFER: tl.constexpr, WORLD: tl.constexpr,
                               NOFF: tl.constexpr, NCAND: tl.constexpr, HANDBACK: tl.constexpr,
                               PER_ROW_CAP: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NOFF)
    stacked = tl.load(offers_ptr + r * (WORLD * OFFER) + j, mask=j < WORLD * OFFER,
                      other=float("-inf"))
    finite_s = (stacked == stacked) & (stacked != float("inf")) & (stacked != float("-inf"))
    total = tl.sum(finite_s.to(tl.int32))
    ordered = tl.sort(stacked, descending=True)
    kth = tl.max(tl.where(j == KIDX, ordered, float("-inf")))
    limit = tl.where(total > TOPK, kth, float("-inf"))
    above = tl.sum((stacked > limit).to(tl.int32))
    live = limit != float("-inf")
    owner = j // OFFER
    earlier = tl.sum(((owner < RANK) & (stacked == limit) & live).to(tl.int32))
    mine = tl.maximum(TOPK - above - earlier, 0)
    # saturation: some rank's last offered score is finite and strictly above the cut
    last = (j % OFFER) == OFFER - 1
    # (the reference checks the offers only when they are narrower than the row)
    sat = (tl.sum((last & finite_s & (stacked > limit)).to(tl.int32)) > 0) & (OFFER < WIDTH)
    nan = tl.sum((stacked != stacked).to(tl.int32)) > 0

    i = tl.arange(0, NCAND)
    inside = i < WIDTH
    v = tl.load(cand_ptr + r * WIDTH + i, mask=inside, other=float("-inf"))
    p = tl.load(pos_ptr + r * WIDTH + i, mask=inside, other=-1)
    finite_v = (v == v) & (v != float("inf")) & (v != float("-inf"))
    n_gt = tl.sum((finite_v & (v > limit)).to(tl.int32))
    n_pl = tl.sum((inside & (i < OFFER) & finite_v & (v == limit)).to(tl.int32))
    n = n_gt + tl.minimum(n_pl, mine)
    # truncation: this rank's first un-offered candidate strictly exceeds the cut
    trunc = tl.sum(((i == OFFER) & inside & finite_v & (v > limit)).to(tl.int32)) > 0
    # the input contract: descending scores, ties in ascending position, no NaN
    v_next = tl.load(cand_ptr + r * WIDTH + i + 1, mask=i + 1 < WIDTH, other=float("-inf"))
    p_next = tl.load(pos_ptr + r * WIDTH + i + 1, mask=i + 1 < WIDTH, other=-1)
    pair = (i + 1) < WIDTH
    broken = pair & ((v < v_next) | ((v == v_next) & finite_v & (p >= p_next)))
    broken = broken | (inside & (v != v))
    bad = tl.sum(broken.to(tl.int32)) > 0
    keep = i < n
    out_mask = i < TOPK
    merged = tl.where(keep, p, -1)
    if HANDBACK:
        # the decoder's position -> slot map + b12x selection_handback_reference:
        # owned, in-row entries become `p // world + row_base`, compacted
        # stably to the front, -1 padding, live count.
        pp = merged.to(tl.int64)
        local = tl.where(pp >= 0, pp, 0) // WORLD
        row_cap = tl.load(cap_ptr + r).to(tl.int64) if PER_ROW_CAP else LCAP
        live = out_mask & (pp >= 0) & (local < row_cap) & ((pp % WORLD) == RANK)
        dest = tl.cumsum(live.to(tl.int32), axis=0) - 1
        count = tl.sum(live.to(tl.int32))
        base = tl.load(base_ptr + r)
        slot = (local + base).to(tl.int32)
        tl.store(sel_ptr + r * TOPK + dest, slot, mask=live)
        tl.store(sel_ptr + r * TOPK + i, tl.full((NCAND,), -1, tl.int32), mask=out_mask & (i >= count))
        tl.store(cnt_ptr + r, count)
    else:
        tl.store(out_val_ptr + r * TOPK + i, tl.where(keep, v, float("-inf")), mask=out_mask)
        tl.store(out_pos_ptr + r * TOPK + i, merged.to(tl.int32), mask=out_mask)
    tl.store(flag_ptr + r, (sat | trunc | bad | nan).to(tl.int8))


def _stacked_offers(offers, world):
    """`[rows, world, offer]` FP32 over the per-rank offers — a view when they
    are the rank slices of one gathered tensor (the DCP score gather), else a copy."""
    first = offers[0]
    rows, offer = (int(v) for v in first.shape)
    if (first.dtype == torch.float32 and all(o.dtype == torch.float32 for o in offers)
            and first.stride() == (world * offer, 1)
            and all(o.stride() == first.stride() and o.data_ptr() == first.data_ptr() + k * offer * 4
                    for k, o in enumerate(offers))):
        return torch.as_strided(first, (rows, world, offer), (world * offer, offer, 1))
    return torch.stack([o.float() for o in offers], dim=1).contiguous()


@triton.jit
def _extract_offer_kernel(cand_v_ptr, offer_ptr, WIDTH, OFFER: tl.constexpr, NCAND: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, NCAND)
    v = tl.load(cand_v_ptr + r * WIDTH + i, mask=i < WIDTH, other=float("-inf"))
    sv = tl.sort(v, descending=True)
    tl.store(offer_ptr + r * OFFER + i, sv, mask=i < OFFER)


def extract_top_offers(candidate_scores, offer):
    """Extract each row's top-`offer` descending scores from unsorted `[rows, width]`
    local candidates (produced by `b12x.attention.dsa_indexer.tiled_topk.run_row_topk`)."""
    rows, width = (int(v) for v in candidate_scores.shape)
    scores = candidate_scores.float().contiguous()
    out = torch.empty((rows, int(offer)), dtype=torch.float32, device=scores.device)
    if rows and offer:
        _extract_offer_kernel[(rows,)](
            scores, out, width, OFFER=int(offer),
            NCAND=triton.next_power_of_2(max(width, int(offer))), num_warps=8)
    return out


@triton.jit
def _sort_topk_2048_kernel(
    val_ptr, idx_ptr,
    out_val_ptr, out_pos_ptr,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr, RANK: tl.constexpr,
    MAP_GLOBAL: tl.constexpr,
):
    """Sort 2048 `(value, index)` outputs from `run_row_topk` in descending score
    order with ascending index tie-breaking (bit-identical to `torch.topk(..., sorted=True)`),
    fusing global position mapping when `MAP_GLOBAL` is set."""
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, WIDTH)
    v = tl.load(val_ptr + r * WIDTH + i)
    idx = tl.load(idx_ptr + r * WIDTH + i)
    bits = v.to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, tl.full((WIDTH,), 0, dtype=tl.uint32), bits)
    is_neg = (bits & 0x80000000) != 0
    ord_v = tl.where(is_neg, ~bits, bits | 0x80000000)
    idx_u = tl.where(idx >= 0, idx.to(tl.uint32), tl.full((WIDTH,), 0x7FFFFFFF, dtype=tl.uint32))
    inv_idx = (~idx_u) & 0xFFFFFFFF
    key = (ord_v.to(tl.uint64) << 32) | inv_idx.to(tl.uint64)
    skey = tl.sort(key, descending=True)
    s_ord = (skey >> 32).to(tl.uint32)
    s_inv_idx = (skey & 0xFFFFFFFF).to(tl.uint32)
    s_idx_u = (~s_inv_idx) & 0xFFFFFFFF
    s_pos_neg = (s_ord & 0x80000000) == 0
    s_bits = tl.where(s_pos_neg, ~s_ord, s_ord & 0x7FFFFFFF)
    sv = s_bits.to(tl.float32, bitcast=True)
    sidx = tl.where(s_idx_u == 0x7FFFFFFF, tl.full((WIDTH,), -1, dtype=tl.int32), s_idx_u.to(tl.int32))
    finite = (sv == sv) & (tl.abs(sv) != float("inf")) & (sidx >= 0)
    if MAP_GLOBAL:
        out_p = tl.where(finite, sidx * WORLD + RANK, -1).to(tl.int32)
    else:
        out_p = tl.where(finite, sidx, -1).to(tl.int32)
    tl.store(out_val_ptr + r * WIDTH + i, tl.where(finite, sv, float("-inf")))
    tl.store(out_pos_ptr + r * WIDTH + i, out_p)


def sort_topk_2048(values, indices, *, world=1, rank=0, map_global=True):
    """Sort `[rows, 2048]` FP32 values and int32 indices descending by score
    (ascending index on ties), optionally mapping valid indices to `idx * world + rank`."""
    rows, width = (int(v) for v in values.shape)
    if width != 2048:
        raise ValueError(f"sort_topk_2048 requires width=2048, got {width}")
    vals = values.float().contiguous()
    idxs = indices.to(torch.int32).contiguous()
    out_v = torch.empty((rows, width), dtype=torch.float32, device=vals.device)
    out_p = torch.empty((rows, width), dtype=torch.int32, device=vals.device)
    if rows:
        _sort_topk_2048_kernel[(rows,)](
            vals, idxs, out_v, out_p,
            WIDTH=2048, WORLD=int(world), RANK=int(rank), MAP_GLOBAL=bool(map_global),
            num_warps=8)
    return out_v, out_p


@triton.jit
def _scores_only_select_unsorted_kernel(
    offers_ptr, cand_ptr, pos_ptr, flag_ptr,
    sel_ptr, cnt_ptr, base_ptr, cap_ptr, LCAP,
    WIDTH, TOPK, KIDX, RANK, OFFER: tl.constexpr, WORLD: tl.constexpr,
    NOFF: tl.constexpr, NCAND: tl.constexpr, PER_ROW_CAP: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NOFF)
    stacked = tl.load(offers_ptr + r * (WORLD * OFFER) + j, mask=j < WORLD * OFFER,
                      other=float("-inf"))
    finite_s = (stacked == stacked) & (stacked != float("inf")) & (stacked != float("-inf"))
    total = tl.sum(finite_s.to(tl.int32))
    ordered = tl.sort(stacked, descending=True)
    kth = tl.max(tl.where(j == KIDX, ordered, float("-inf")))
    limit = tl.where(total > TOPK, kth, float("-inf"))
    above = tl.sum((stacked > limit).to(tl.int32))
    live_cut = limit != float("-inf")
    owner = j // OFFER
    earlier = tl.sum(((owner < RANK) & (stacked == limit) & live_cut).to(tl.int32))
    mine = tl.maximum(TOPK - above - earlier, 0)
    last = (j % OFFER) == OFFER - 1
    sat = (tl.sum((last & finite_s & (stacked > limit)).to(tl.int32)) > 0) & (OFFER < WIDTH)
    nan = tl.sum((stacked != stacked).to(tl.int32)) > 0

    i = tl.arange(0, NCAND)
    inside = i < WIDTH
    v = tl.load(cand_ptr + r * WIDTH + i, mask=inside, other=float("-inf"))
    p = tl.load(pos_ptr + r * WIDTH + i, mask=inside, other=-1)
    finite_v = (v == v) & (v != float("inf")) & (v != float("-inf"))
    gt = inside & finite_v & (v > limit)
    eq = inside & finite_v & (v == limit) & live_cut
    n_gt = tl.sum(gt.to(tl.int32))
    n_eq = tl.sum(eq.to(tl.int32))
    trunc = n_gt > OFFER
    if (n_eq > mine) & (mine > 0):
        eq_pos = tl.where(eq, p, 2147483647)
        eq_sorted = tl.sort(eq_pos, descending=False)
        p_cut = tl.max(tl.where(i == (mine - 1), eq_sorted, -1))
        take_eq = eq & (p <= p_cut)
    else:
        take_eq = eq & (mine > 0)
    keep = gt | take_eq
    pp = tl.where(keep, p, -1).to(tl.int64)
    local = tl.where(pp >= 0, pp, 0) // WORLD
    row_cap = tl.load(cap_ptr + r).to(tl.int64) if PER_ROW_CAP else LCAP
    live = (i < TOPK) & (pp >= 0) & (local < row_cap) & ((pp % WORLD) == RANK)
    dest = tl.cumsum(live.to(tl.int32), axis=0) - 1
    count = tl.sum(live.to(tl.int32))
    base = tl.load(base_ptr + r)
    slot = (local + base).to(tl.int32)
    tl.store(sel_ptr + r * TOPK + dest, slot, mask=live)
    tl.store(sel_ptr + r * TOPK + i, tl.full((NCAND,), -1, tl.int32),
             mask=(i < TOPK) & (i >= count))
    tl.store(cnt_ptr + r, count)
    bad = tl.sum((inside & (v != v)).to(tl.int32)) > 0
    tl.store(flag_ptr + r, (sat | trunc | bad | nan).to(tl.int8))


def scores_only_select(offers, candidate_scores, candidate_positions, *, topk, world, rank,
                       handback=None, sorted_candidates=True):
    """`(values [rows, topk] FP32, positions [rows, topk] int32, flag [] bool)` —
    the sync-free scores-only selection in one launch (see the kernel note).
    `offers`: the `world` per-rank `[rows, offer]` FP32 offers in rank order.
    `handback=(selected [rows, topk] int32, counts [rows] int32, row_base [rows]
    int64, local_capacity)`: write this rank's compacted local slots + counts
    (the decoder map + selection hand-back) instead; values/positions are None.
    `local_capacity` is either a per-row `[rows]` int64 device tensor (live
    under dynamic extents and CUDA graphs) or a uniform scalar int."""
    rows, width = (int(v) for v in candidate_scores.shape)
    offer = int(offers[0].shape[1])
    stacked = _stacked_offers(offers, world)
    scores = candidate_scores.float().contiguous()
    positions = candidate_positions.contiguous()
    flags = torch.empty((rows,), dtype=torch.int8, device=scores.device)
    if handback is None:
        out_val = torch.empty((rows, topk), dtype=torch.float32, device=scores.device)
        out_pos = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
        sel, cnt, base, cap_ptr, lcap, per_row_cap = out_pos, flags, flags, flags, 0, False
    else:
        sel, cnt, base, lcap_arg = handback
        out_val = out_pos = None
        if isinstance(lcap_arg, torch.Tensor):
            cap_ptr = lcap_arg.reshape(-1).to(torch.int64).contiguous()
            if int(cap_ptr.numel()) != rows:
                raise ValueError(
                    f"scores_only_select: per-row local_capacity has {int(cap_ptr.numel())} "
                    f"entries for {rows} rows")
            lcap, per_row_cap = 0, True
        else:
            cap_ptr, lcap, per_row_cap = base, int(lcap_arg), False
    noff = triton.next_power_of_2(world * offer)
    ncand = triton.next_power_of_2(max(width, topk))
    if not sorted_candidates and handback is not None:
        _scores_only_select_unsorted_kernel[(rows,)](
            stacked, scores, positions, flags,
            sel, cnt, base, cap_ptr, lcap,
            width, topk, min(topk, world * offer) - 1, rank,
            OFFER=offer, WORLD=world, NOFF=noff, NCAND=ncand,
            PER_ROW_CAP=per_row_cap, num_warps=8)
    else:
        _scores_only_select_kernel[(rows,)](stacked, scores, positions,
                                            flags if out_val is None else out_val,
                                            sel if out_pos is None else out_pos, flags,
                                            sel, cnt, base, cap_ptr, lcap,
                                            width, topk, min(topk, world * offer) - 1, rank,
                                            OFFER=offer, WORLD=world, NOFF=noff, NCAND=ncand,
                                            HANDBACK=handback is not None,
                                            PER_ROW_CAP=per_row_cap, num_warps=8)
    flag = flags[0] if rows == 1 else flags.any()
    return out_val, out_pos, flag


# --------------------------------------------------------------------------
# consult18 P2: the MoE route (moe._route_from_logits, n_group == 1, top-8 of
# 256, renormalised, scaled) in one launch per row. torch's behaviour pinned
# on the card (harness/route_probe.py): sigmoid = 1 / (1 + expf(-x)) (IEEE
# div); topk(sorted=False) returns the keys above the k-th in ascending index,
# then the k-th's ties in ascending index; the 8-way sum adds
# ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)). Bit-identical (route_check.py).
# --------------------------------------------------------------------------
@triton.jit
def _moe_route_kernel(logits_ptr, bias_ptr, w_ptr, ids_ptr, E, scale, stride_r,
                      EB: tl.constexpr, K: tl.constexpr, NORM: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, EB)
    inside = e < E
    x = tl.load(logits_ptr + r * stride_r + e, mask=inside, other=0.0)
    score = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-x))
    choice = score + tl.load(bias_ptr + e, mask=inside, other=0.0)
    choice = tl.where(inside, choice, float("-inf"))
    ordered = tl.sort(choice, descending=True)
    kth = tl.max(tl.where(e == K - 1, ordered, float("-inf")))
    gt = choice > kth
    eq = choice == kth
    n_gt = tl.sum(gt.to(tl.int32))
    eq_rank = tl.cumsum(eq.to(tl.int32), axis=0) - 1
    take = gt | (eq & (eq_rank < K - n_gt))
    # torch's order: the keys above the k-th in ascending index, then its ties
    dest = tl.where(gt, tl.cumsum(gt.to(tl.int32), axis=0) - 1, n_gt + eq_rank)
    a0 = tl.sum(tl.where(take & (dest == 0), score, 0.0))
    a1 = tl.sum(tl.where(take & (dest == 1), score, 0.0))
    a2 = tl.sum(tl.where(take & (dest == 2), score, 0.0))
    a3 = tl.sum(tl.where(take & (dest == 3), score, 0.0))
    a4 = tl.sum(tl.where(take & (dest == 4), score, 0.0))
    a5 = tl.sum(tl.where(take & (dest == 5), score, 0.0))
    a6 = tl.sum(tl.where(take & (dest == 6), score, 0.0))
    a7 = tl.sum(tl.where(take & (dest == 7), score, 0.0))
    if NORM:
        total = ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))
        denom = total + 1e-20
        w = libdevice.div_rn(score, denom) * scale
    else:
        w = score * scale
    tl.store(w_ptr + r * K + dest, w, mask=take)
    tl.store(ids_ptr + r * K + dest, e.to(tl.int64), mask=take)


def moe_route(logits, bias, *, top_k, scale, norm, ids_dtype=torch.int64):
    """`(weights [rows, top_k] FP32, ids [rows, top_k] ids_dtype)` — moe._route_from_logits
    for n_group == 1 and top_k == 8 in one launch (bit-identical). Row-strided
    logits (unit column stride) are read in place (round 15)."""
    rows, experts = (int(v) for v in logits.shape)
    if top_k != 8:
        raise ValueError("moe_route covers the top-8 route (the 8-way sum order is pinned)")
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    w = torch.empty((rows, top_k), dtype=torch.float32, device=logits.device)
    ids = torch.empty((rows, top_k), dtype=ids_dtype, device=logits.device)
    _moe_route_kernel[(rows,)](logits, bias.contiguous(), w, ids, experts, float(scale),
                               int(logits.stride(0)) if rows else experts,
                               EB=triton.next_power_of_2(experts), K=top_k, NORM=bool(norm),
                               num_warps=4)
    return w, ids



# --------------------------------------------------------------------------
# Round 15 (decode kernel diet): elementwise chains in one launch each, every
# op in torch's own formula and rounding (exhaustively checked over all BF16
# inputs in /opt/h4/state/dev/diet_ops.py): sigmoid / silu are
# `1 / (1 + expf(-x))` and `x / (1 + expf(-x))` in FP32 (libdevice expf, IEEE
# division) rounded to BF16 once; products are FP32 products rounded once.
# Launched with `enable_reflect_ftz=False`: torch keeps FP32 subnormals, and
# Triton's default libdevice flush-to-zero differs there (sigmoid at x <= -87.5,
# silu of subnormal inputs).
# --------------------------------------------------------------------------
@triton.jit
def _sigmoid_gate_kernel(a_ptr, g_ptr, out_ptr, N, V, a_sr, a_sh, a_sv, g_stride,
                         BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < N
    g = tl.load(g_ptr + r * g_stride + offs, mask=live, other=0.0).to(tl.float32)
    s = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    h = offs // V
    a = tl.load(a_ptr + r * a_sr + h * a_sh + (offs - h * V) * a_sv, mask=live,
                other=0.0).to(tl.float32)
    tl.store(out_ptr + r * N + offs, libdevice.mul_rn(a, s).to(tl.bfloat16), mask=live)


@triton.jit
def _sigmoid_gate_sink_head_kernel(
    a_ptr, g_ptr, lse_ptr, sink_ptr, out_ptr,
    H, V: tl.constexpr,
    a_sr, a_sh, a_sv, g_stride, lse_sr, lse_sh,
    LN2: tl.constexpr, BLOCK_V: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    lse_val = tl.load(lse_ptr + r * lse_sr + h * lse_sh).to(tl.float64)
    sink_val = tl.load(sink_ptr + h).to(tl.float64)
    lse_e = lse_val * LN2
    factor64 = 1.0 / (1.0 + tl.exp(-(lse_e - sink_val)))
    factor_o = factor64.to(tl.bfloat16).to(tl.float32)

    offs = tl.arange(0, BLOCK_V)
    live = offs < V
    g_off = h * V + offs
    g = tl.load(g_ptr + r * g_stride + g_off, mask=live, other=0.0).to(tl.float32)
    s_v = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    a = tl.load(a_ptr + r * a_sr + h * a_sh + offs * a_sv, mask=live, other=0.0).to(tl.float32)
    a_folded = (a * factor_o).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + r * (H * V) + g_off, libdevice.mul_rn(a_folded, s_v).to(tl.bfloat16),
             mask=live)


def sigmoid_gate(attn_output, gate_raw, *, lse=None, sink=None):
    """`(attn_output * sigmoid(gate_raw).view_as(attn_output)).reshape(rows, -1)`
    for BF16 operands, contiguous [rows, heads * v] out (bitwise the same);
    `attn_output` [rows, heads, v] at any strides (the expansion's permuted view).
    When `lse` ([rows, heads] FP32 base-2) and `sink` ([heads] FP32) are provided,
    fuses `PreparedSinkFold`'s exact FP64->BF16 scaling in 1 warp per (row, head)
    at 0-ULP bit-exact parity."""
    rows, heads, V = (int(v) for v in attn_output.shape)
    N = heads * V
    g = gate_raw.reshape(rows, -1)
    if int(g.shape[1]) != N or g.stride(-1) != 1:
        raise ValueError("sigmoid_gate needs a [rows, heads * v] gate with unit column stride")
    out = torch.empty((rows, N), dtype=torch.bfloat16, device=attn_output.device)
    if rows and N:
        sr, sh, sv = (int(v) for v in attn_output.stride())
        if lse is not None and sink is not None:
            sink_f32 = sink.reshape(-1) if sink.dtype == torch.float32 else sink.reshape(-1).float()
            if not sink_f32.is_contiguous():
                sink_f32 = sink_f32.contiguous()
            _sigmoid_gate_sink_head_kernel[(rows, heads)](
                attn_output, g, lse, sink_f32, out,
                heads, V, sr, sh, sv, g.stride(0), int(lse.stride(0)), int(lse.stride(1)),
                LN2=_LN2_F64, BLOCK_V=triton.next_power_of_2(V),
                num_warps=1, enable_reflect_ftz=False)
            return out
        block = min(4096, triton.next_power_of_2(N))
        _sigmoid_gate_kernel[(rows, triton.cdiv(N, block))](attn_output, g, out, N, V, sr, sh, sv,
                                                            g.stride(0), BLOCK=block,
                                                            enable_reflect_ftz=False)
    return out


@triton.jit
def _swiglu_f32_kernel(g_ptr, u_ptr, out_ptr, N, g_stride, u_stride, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < N
    g = tl.load(g_ptr + r * g_stride + offs, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)
    u = tl.load(u_ptr + r * u_stride + offs, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)
    act = libdevice.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + r * N + offs, libdevice.mul_rn(act, u).to(tl.bfloat16), mask=live)


def swiglu_f32(gate32, up32):
    """`silu(gate32.to(bf16)) * up32.to(bf16)` (BF16 out, contiguous) from FP32
    row-strided views — the cast, the activation and the product in one launch."""
    rows, N = (int(v) for v in gate32.shape)
    if tuple(up32.shape) != (rows, N) or gate32.stride(-1) != 1 or up32.stride(-1) != 1:
        raise ValueError("swiglu_f32 needs two [rows, N] FP32 views with unit column stride")
    out = torch.empty((rows, N), dtype=torch.bfloat16, device=gate32.device)
    if rows and N:
        block = min(4096, triton.next_power_of_2(N))
        _swiglu_f32_kernel[(rows, triton.cdiv(N, block))](gate32, up32, out, N, gate32.stride(0),
                                                          up32.stride(0), BLOCK=block,
                                                          enable_reflect_ftz=False)
    return out


@triton.jit
def _candidate_pick_kernel(v_ptr, i_ptr, out_ptr, n, world, rank, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    v = tl.load(v_ptr + offs, mask=live, other=0.0)
    idx = tl.load(i_ptr + offs, mask=live, other=0)
    finite = (v == v) & (tl.abs(v) != float("inf"))
    tl.store(out_ptr + offs, tl.where(finite, idx * world + rank, -1).to(tl.int32), mask=live)


def candidate_pick(values, indices, *, world, rank):
    """`where(isfinite(values), columns[indices], -1).to(int32)` with
    columns[j] = j * world + rank (j < width) — the padded columns past the
    width only ever carry -inf scores, so the gather is the affine map."""
    v = values.contiguous()
    i = indices.contiguous()
    out = torch.empty(v.shape, dtype=torch.int32, device=v.device)
    n = int(v.numel())
    if n:
        block = 1024
        _candidate_pick_kernel[(triton.cdiv(n, block),)](v, i, out, n, int(world), int(rank),
                                                         BLOCK=block)
    return out


@triton.jit
def _store_owned_rows_kernel(table_ptr, values_ptr, kept_ptr, slots_ptr, safe_ptr, D, v_stride,
                             BLOCK_D: tl.constexpr):
    j = tl.program_id(0)
    if tl.load(slots_ptr + j) >= 0:
        k = tl.load(kept_ptr + j).to(tl.int64)
        dst = tl.load(safe_ptr + j).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        live = offs < D
        v = tl.load(values_ptr + k * v_stride + offs, mask=live, other=0.0)
        tl.store(table_ptr + dst * D + offs, v.to(table_ptr.dtype.element_ty), mask=live)


def store_owned_rows(table, values, kept, slots, safe):
    """The decode-graph `_store`: rows with `slots >= 0` write
    `values[kept].to(table.dtype)` at `safe`; the others are left untouched (the
    original rewrites them with their own bytes) — the same table bytes."""
    D = int(table.shape[1])
    n = int(slots.numel())
    if values.stride(-1) != 1 or not table.is_contiguous():
        raise ValueError("store_owned_rows needs unit column strides and a contiguous table")
    if n:
        _store_owned_rows_kernel[(n,)](table, values, kept, slots, safe, D, values.stride(0),
                                       BLOCK_D=triton.next_power_of_2(D))


# --------------------------------------------------------------------------
# consult18 P3 (numerics class): INT8 wire for the CE head gather / LSE
# partials — symmetric INT8 per row (one FP32 scale per `width` values).
# --------------------------------------------------------------------------
@triton.jit
def _quant_rows_int8_kernel(x_ptr, q_ptr, s_ptr, N, W, BLOCK_W: tl.constexpr, ROWS: tl.constexpr):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, BLOCK_W)
    mask = (r[:, None] < N) & (c[None, :] < W)
    x = tl.load(x_ptr + r[:, None].to(tl.int64) * W + c[None, :], mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q = libdevice.rint(x / scale[:, None])
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(q_ptr + r[:, None].to(tl.int64) * W + c[None, :], q.to(tl.int8), mask=mask)
    tl.store(s_ptr + r, scale, mask=r < N)


@triton.jit
def _dequant_rows_int8_kernel(q_ptr, s_ptr, out_ptr, N, W, BLOCK_W: tl.constexpr, ROWS: tl.constexpr):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, BLOCK_W)
    mask = (r[:, None] < N) & (c[None, :] < W)
    q = tl.load(q_ptr + r[:, None].to(tl.int64) * W + c[None, :], mask=mask, other=0).to(tl.float32)
    s = tl.load(s_ptr + r, mask=r < N, other=0.0)
    tl.store(out_ptr + r[:, None].to(tl.int64) * W + c[None, :], (q * s[:, None]).to(tl.bfloat16),
             mask=mask)


def quant_rows_int8(x, q_out, s_out):
    """`x` [N, W] (contiguous) -> `q_out` int8 [N, W], `s_out` FP32 [N] (amax / 127)."""
    n, w = (int(v) for v in x.shape)
    rows = max(1, 4096 // triton.next_power_of_2(w))
    _quant_rows_int8_kernel[(triton.cdiv(n, rows),)](x, q_out, s_out, n, w,
                                                     BLOCK_W=triton.next_power_of_2(w), ROWS=rows,
                                                     num_warps=4)


def dequant_rows_int8(q, s, out):
    """int8 [N, W] x FP32 [N] -> BF16 `out` [N, W]."""
    n, w = (int(v) for v in q.shape)
    rows = max(1, 4096 // triton.next_power_of_2(w))
    _dequant_rows_int8_kernel[(triton.cdiv(n, rows),)](q, s, out, n, w,
                                                       BLOCK_W=triton.next_power_of_2(w), ROWS=rows,
                                                       num_warps=4)


@triton.jit
def _dequant_slots_kernel(base_ptr, src_ptr, dst_ptr, out_ptr, N, W, SLOT, SOFF, HPR, QROWS,
                          HEAD_MAJOR: tl.constexpr, BLOCK_W: tl.constexpr, ROWS: tl.constexpr):
    k = tl.program_id(1)
    slot = tl.load(src_ptr + k).to(tl.int64)
    dst = tl.load(dst_ptr + k).to(tl.int64)
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, BLOCK_W)
    mask = (r[:, None] < N) & (c[None, :] < W)
    q_base = base_ptr + slot * SLOT
    q = tl.load(q_base + r[:, None].to(tl.int64) * W + c[None, :], mask=mask, other=0).to(tl.float32)
    s_base = (base_ptr + slot * SLOT + SOFF).to(tl.pointer_type(tl.float32))
    sc = tl.load(s_base + r, mask=r < N, other=0.0)
    if HEAD_MAJOR:
        # Option 1 (PERF-PLAN.md Step 3): head-major store — flat `r` is
        # `row * HPR + head_local` and lands at `[dst * HPR + head_local, row]`
        # of the contiguous `[world * HPR, QROWS, W]` gather target, so the
        # gather needs no permute/reshape copy after the wire.
        off = ((dst * HPR + r % HPR) * QROWS + r // HPR).to(tl.int64) * W
        tl.store(out_ptr + off[:, None] + c[None, :], (q * sc[:, None]).to(tl.bfloat16),
                 mask=mask)
    else:
        out = out_ptr + dst * N * W
        tl.store(out + r[:, None].to(tl.int64) * W + c[None, :], (q * sc[:, None]).to(tl.bfloat16),
                 mask=mask)


def dequant_slots_int8(slots, sources, soff, n, width, out, dests=None,
                       head_major=False, hpr=None, rows=None):
    """`slots` int8 [S, slot] (one inbound slot per source rank: n*width INT8
    values, then n FP32 scales at byte `soff`); `sources` int32 device index of
    the slots to read -> `out` BF16 [*, n, width] at positions `dests` (int32;
    default 0..k-1) — one launch.

    `head_major=True` (Option 1, PERF-PLAN.md Step 3): `out` is the contiguous
    head-major gather target `[world * hpr, rows, width]` (`hpr * rows == n`)
    and slot row `r` (`row * hpr + head_local`) stores at
    `[origin * hpr + head_local, row]` — the gather then needs no
    permute/reshape copy (and downstream `q_nope` slices keep disjoint batch
    strides)."""
    k = int(sources.numel())
    if dests is None:
        raise ValueError("dequant_slots_int8 needs its destination index (built outside "
                         "the overlapped loop)")
    if head_major and (hpr is None or rows is None or int(hpr) * int(rows) != int(n)):
        raise ValueError("dequant_slots_int8(head_major=True) needs hpr and rows "
                         "with hpr * rows == n")
    rows_per_block = max(1, 4096 // triton.next_power_of_2(width))
    _dequant_slots_kernel[(triton.cdiv(n, rows_per_block), k)](slots.view(torch.int8), sources,
                                                              dests, out, n, width,
                                                              int(slots.stride(0)), int(soff),
                                                              int(hpr or 1), int(rows or 1),
                                                              HEAD_MAJOR=bool(head_major),
                                                              BLOCK_W=triton.next_power_of_2(width),
                                                              ROWS=rows_per_block, num_warps=4)


# --------------------------------------------------------------------------
# N4a (NEON-LEVERS): the CeExchange LSE relay's fused dequant -> merge ->
# requant.  Two kernels replace `_lse_relay_int8`'s staging chain (64 MiB
# `head_major` permute, the 2 x 32 MiB `mine4_in` / `theirs4_in` dequant
# staging, `out4.to(bf16)` + requant, the `torch.stack` pair merge and the
# final `.permute(1, 0, 2).contiguous()` copy) with the same per-element
# arithmetic the eager chain runs:
# - INT8 dequant is `(q * s)` FP32 then one BF16 round, widened back to FP32
#   for the merge (the eager chain's `dequant_*_int8` -> BF16 -> `.float()`);
# - the merge is `_merge_kernel`'s expression ladder verbatim (0-start
#   `add_rn` / `mul_rn` source accumulation in source order, `exp2` / `log2`
#   from libdevice, `div_rn`, the `seen` / `-inf` guards);
# - the requant is `_quant_rows_int8_kernel` verbatim (BF16 round of the FP32
#   merge output, `amax / 127` scale, `rint`, clamp to +-127).
# Bit-exactness against `_lse_relay_int8` on identical inputs is the hard
# gate (gpu/n4a_lse_fuse_verify.py, wire bytes included); `HY4_LSE_FUSE=off`
# is the untouched legacy chain.
# --------------------------------------------------------------------------

@triton.jit
def _lse_merge2_fp32(lv0, lv1, pv0, pv1, BLOCK_W: tl.constexpr):
    peak = tl.maximum(lv0, lv1)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    w = libdevice.exp2(libdevice.sub_rn(lv0, peak))
    total = libdevice.add_rn(total, w)
    acc = libdevice.add_rn(acc, libdevice.mul_rn(pv0, w))
    w = libdevice.exp2(libdevice.sub_rn(lv1, peak))
    total = libdevice.add_rn(total, w)
    acc = libdevice.add_rn(acc, libdevice.mul_rn(pv1, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    return out, lse


@triton.jit
def _lse_quant_owners_kernel(x_ptr, x_row_stride, x_head_stride, owners_ptr,
                             q_ptr, s_ptr, N, ROWS, HPR, W,
                             BLOCK_W: tl.constexpr, ROWS_PER: tl.constexpr):
    """`_quant_rows_int8_kernel`'s math over only the relay's forwarded owner
    blocks (`owners` holds their head-block ranks); owner block row `r`
    (`r = head_local * ROWS + row`) quantizes the same values the full
    `head_major` quant would: `x[row, owner * HPR + head_local, :]`."""
    k = tl.program_id(1)
    owner = tl.load(owners_ptr + k).to(tl.int64)
    r = tl.program_id(0) * ROWS_PER + tl.arange(0, ROWS_PER)
    c = tl.arange(0, BLOCK_W)
    mask = (r[:, None] < N) & (c[None, :] < W)
    head_local = r // ROWS
    row = r % ROWS
    x_base = (x_ptr + row[:, None].to(tl.int64) * x_row_stride
              + (owner * HPR + head_local)[:, None].to(tl.int64) * x_head_stride)
    x = tl.load(x_base + c[None, :], mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q = libdevice.rint(x / scale[:, None])
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    out_row = owner * N + r
    tl.store(q_ptr + out_row[:, None].to(tl.int64) * W + c[None, :], q.to(tl.int8), mask=mask)
    tl.store(s_ptr + out_row, scale, mask=r < N)


@triton.jit
def _lse_src_lv(base, SLOT, SOFF, LOFF, src, owner,
                lse_ptr, h, row, hr,
                HPR: tl.constexpr, ROWS: tl.constexpr, SELF: tl.constexpr):
    """N4a phase-1 source lookup (LSE part): source `src`'s FP32 base-2 LSE
    for this program's (head h, row row) — `owner`'s exact LSE row for the ME
    source (the chain keeps its own partials exact), the wire slot's FP32
    LSE part otherwise.  `SELF` is the calling rank (the `src == SELF`
    branch test); `owner` is which head block to read (ME or PARTNER) —
    do not swap them.  `src` / `owner` / `SELF` are compile-time, so each
    call site folds to a single load + one branch-free address path."""
    if src == SELF:
        head = owner * HPR + h
        lv = tl.load(lse_ptr + head * ROWS + row)
    else:
        slot_l = (base + src * SLOT + LOFF).to(tl.pointer_type(tl.float32))
        lv = tl.load(slot_l + hr)
    return lv


@triton.jit
def _lse_src_pv(base, SLOT, SOFF, src, owner,
                p_ptr, p_row_stride, p_head_stride,
                h, row, hr, c, W,
                HPR: tl.constexpr, SELF: tl.constexpr, BLOCK_W: tl.constexpr):
    """N4a phase-1 source lookup (partials): `owner`'s exact BF16 partial row
    widened to FP32 for the ME source, the wire slot's `dequant_slots_int8`
    value (`(q * s)` FP32 -> one BF16 round -> FP32) otherwise — the eager
    chain's in-switch dequant arithmetic, unchanged.  `SELF` is the calling
    rank (the `src == SELF` branch test); `owner` is the head block to read."""
    if src == SELF:
        head = owner * HPR + h
        pv = tl.load(p_ptr + row * p_row_stride + head * p_head_stride + c,
                     mask=c < W, other=0.0).to(tl.float32)
    else:
        slot_q = (base + src * SLOT).to(tl.pointer_type(tl.int8))
        slot_s = (base + src * SLOT + SOFF).to(tl.pointer_type(tl.float32))
        qv = tl.load(slot_q + hr * W + c, mask=c < W, other=0).to(tl.float32)
        sc = tl.load(slot_s + hr)
        pv = tl.cast(qv * sc, tl.bfloat16).to(tl.float32)
    return pv


@triton.jit
def _lse_switch_merge_kernel(p_ptr, p_row_stride, p_head_stride, lse_ptr,
                             half0, half1, SLOT, SOFF, LOFF,
                             mine_ptr, mine_lse_ptr, q_ptr, s_ptr, out_lse_ptr,
                             N, ROWS, W,
                             HPR: tl.constexpr, ME: tl.constexpr, PARTNER: tl.constexpr,
                             SWITCH: tl.constexpr, NS: tl.constexpr, BLOCK_W: tl.constexpr):
    """N4a phase 1: the in-switch N-source merge for this rank's own heads
    (FP32 `mine`) and for the partner's heads, requantized straight to the
    INT8 wire (`q` / `s`) with its merged LSE.  One program per (head, row);
    sources load in `SWITCH` order (sorted(me, *local) = the eager chain's
    `torch.stack` source order) — exact BF16 for `ME`, INT8 wire slots
    otherwise.

    N = len(SWITCH) = the switch group's rank count — any N >= 1, derived by
    the wrapper from the process-group layout (world=2 / 1-rank groups ->
    N=1; world=8 / 4-rank groups -> N=4).  The merge is `_merge_head_major`'s
    expression ladder over N sources (0-start `add_rn` / `mul_rn` source
    accumulation in source order, `exp2` / `log2` from libdevice, the
    `seen` / `-inf` guards).  `NS` / `SWITCH` are constexpr and the source
    loop is `tl.static_range` (unrolled at trace time), so every `SWITCH[s]`
    index and `src == ME` test is a compile-time constant — a plain `range`
    loop would leave `s` a runtime loop var and break constexpr indexing
    (the wave-B compile defect)."""
    hr = tl.program_id(0)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    block_off = (hr * W + c).to(tl.int64)

    # -- this rank's own heads: N-source merge in SWITCH source order -------
    peak = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[0], ME,
                       lse_ptr, h, row, hr, HPR, ROWS, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[s], ME,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[s], ME,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        pv = _lse_src_pv(half0, SLOT, SOFF, SWITCH[s], ME,
                         p_ptr, p_row_stride, p_head_stride,
                         h, row, hr, c, W, HPR, ME, BLOCK_W)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    mine_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    mine_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(mine_ptr + block_off, mine_out, mask=mask)
    tl.store(mine_lse_ptr + hr, mine_lse)

    # -- the partner's heads: the same ladder over the same source order ----
    peak = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[0], PARTNER,
                       lse_ptr, h, row, hr, HPR, ROWS, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[s], PARTNER,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[s], PARTNER,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        pv = _lse_src_pv(half1, SLOT, SOFF, SWITCH[s], PARTNER,
                         p_ptr, p_row_stride, p_head_stride,
                         h, row, hr, c, W, HPR, ME, BLOCK_W)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    theirs_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    theirs_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(out_lse_ptr + hr, theirs_lse)
    # the eager chain's `quant_rows_int8(out4.to(torch.bfloat16)...)` math
    x = tl.cast(theirs_out, tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q = libdevice.rint(x / scale)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(q_ptr + block_off, q.to(tl.int8), mask=mask)
    tl.store(s_ptr + hr, scale)


@triton.jit
def _lse_final_merge_kernel(mine4_ptr, mine4_lse_ptr, base0, SLOT, SOFF, LOFF,
                            out_ptr, out_lse_ptr, N, ROWS, W,
                            HPR: tl.constexpr, PARTNER: tl.constexpr, BLOCK_W: tl.constexpr):
    """N4a phase 2: the 2-source pair merge (this switch's FP32 result + the
    partner's INT8 wire payload) straight to the final row-major
    `[rows, hpr, width]` BF16 + `[rows, hpr]` FP32 LSE (the eager chain's
    `dequant_rows_int8` -> `torch.stack` -> merge -> `.to(bf16).permute(...)`)."""
    hr = tl.program_id(0)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    l0 = tl.load(mine4_lse_ptr + hr)
    p0 = tl.load(mine4_ptr + hr * W + c, mask=mask, other=0.0)
    slot_q = (base0 + PARTNER * SLOT).to(tl.pointer_type(tl.int8))
    slot_s = (base0 + PARTNER * SLOT + SOFF).to(tl.pointer_type(tl.float32))
    slot_l = (base0 + PARTNER * SLOT + LOFF).to(tl.pointer_type(tl.float32))
    l1 = tl.load(slot_l + hr)
    qv = tl.load(slot_q + hr * W + c, mask=mask, other=0).to(tl.float32)
    sc = tl.load(slot_s + hr)
    p1 = tl.cast(qv * sc, tl.bfloat16).to(tl.float32)
    out, lse = _lse_merge2_fp32(l0, l1, p0, p1, BLOCK_W)
    tl.store(out_ptr + (row * HPR + h).to(tl.int64) * W + c,
             tl.cast(out, tl.bfloat16), mask=mask)
    tl.store(out_lse_ptr + row * HPR + h, lse)


def quant_owner_blocks_int8(x, owners, q_all, s_all, *, rows, hpr, width,
                            owner_bounds=None):
    """N4a: `quant_rows_int8` over only the LSE relay's forwarded owner blocks
    (`owners` int32 [K]: the head-block ranks whose quantized rows are put on
    the wire) into the same `q_all` / `s_all` layout the full quant fills —
    the emitted rows are bit-identical to `quant_rows_int8(head_major.view(...))`.
    `x` is `partials` `[rows, heads, width]` (read via strides: no
    `head_major` permute staging). Pass `owner_bounds=(lo, hi)` from host-known
    owner indices to validate range without a device-to-host sync."""
    n = int(hpr) * int(rows)
    k = int(owners.numel())
    if k == 0:
        return
    if x.stride(2) != 1:
        x = x.contiguous()
    if owner_bounds is not None:
        lo, hi = int(owner_bounds[0]), int(owner_bounds[1])
    else:
        lo, hi = int(owners.min()), int(owners.max())
    if lo < 0 or (hi + 1) * int(hpr) > int(x.shape[1]):
        raise ValueError(f"owner blocks [{lo}..{hi}] outside the "
                         f"{int(x.shape[1]) // int(hpr)} head blocks of x")
    rows_per = max(1, 4096 // triton.next_power_of_2(width))
    _lse_quant_owners_kernel[(triton.cdiv(n, rows_per), k)](
        x, x.stride(0), x.stride(1), owners, q_all, s_all, n, int(rows), int(hpr), int(width),
        BLOCK_W=triton.next_power_of_2(width), ROWS_PER=rows_per, num_warps=4)


def lse_switch_merge_int8(partials, lse_major, half0, half1, *, rows, hpr, width,
                          soff, lse_part, slot_stride, switch_ranks, me, partner,
                          mine, mine_lse, q, s, out_lse):
    """N4a fused phase 1 (`_lse_relay_int8`'s step 2 + `out4.to(bf16)` +
    requant in one launch).  `half0` / `half1` are the int8 wire-slot views
    `[world, lse_slot]` of the two relay halves; `switch_ranks` is the eager
    chain's `sorted((me, *local))` source order (its `torch.stack` axis) —
    the switch-group layout DERIVED FROM THE PROCESS GROUP by the CeExchange
    caller, not a fabric constant.  N = len(switch_ranks) sources merge here
    (N=1 for a world=2 / 1-rank-group run, N=4 for world=8 / 4-rank groups,
    any N >= 1 in between)."""
    switch = tuple(int(v) for v in switch_ranks)
    ns = len(switch)
    if ns < 1:
        raise ValueError("lse_switch_merge_int8 needs at least one switch source")
    if int(me) not in switch:
        raise ValueError(f"switch_ranks {switch} must contain me={int(me)}")
    if len(set(switch)) != ns:
        raise ValueError(f"switch_ranks {switch} has duplicate sources")
    n = int(hpr) * int(rows)
    if partials.stride(2) != 1:
        partials = partials.contiguous()
    block = triton.next_power_of_2(width)
    _lse_switch_merge_kernel[(n,)](
        partials, partials.stride(0), partials.stride(1), lse_major,
        half0, half1, int(slot_stride), int(soff), int(lse_part),
        mine, mine_lse, q, s, out_lse,
        n, int(rows), int(width),
        HPR=int(hpr), ME=int(me), PARTNER=int(partner),
        SWITCH=switch, NS=ns, BLOCK_W=block)


@triton.jit
def _lse_switch_merge_partner_int8_kernel(
    p_ptr, p_row_stride, p_head_stride, lse_ptr,
    half1, SLOT, SOFF, LOFF,
    q_ptr, s_ptr, out_lse_ptr,
    N, ROWS, W,
    HPR: tl.constexpr, ME: tl.constexpr, PARTNER: tl.constexpr,
    SWITCH: tl.constexpr, NS: tl.constexpr, BLOCK_W: tl.constexpr,
):
    """Partner-only half of `_lse_switch_merge_kernel` so the cross-island INT8
    transfer starts while this rank merges its own heads."""
    hr = tl.program_id(0)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    block_off = (hr * W + c).to(tl.int64)

    peak = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[0], PARTNER,
                       lse_ptr, h, row, hr, HPR, ROWS, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[s], PARTNER,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[s], PARTNER,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        pv = _lse_src_pv(half1, SLOT, SOFF, SWITCH[s], PARTNER,
                         p_ptr, p_row_stride, p_head_stride,
                         h, row, hr, c, W, HPR, ME, BLOCK_W)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    theirs_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    theirs_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(out_lse_ptr + hr, theirs_lse)
    x = tl.cast(theirs_out, tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q = libdevice.rint(x / scale)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(q_ptr + block_off, q.to(tl.int8), mask=mask)
    tl.store(s_ptr + hr, scale)


@triton.jit
def _lse_switch_merge_mine_int8_kernel(
    p_ptr, p_row_stride, p_head_stride, lse_ptr,
    half0, SLOT, SOFF, LOFF,
    mine_ptr, mine_lse_ptr,
    N, ROWS, W,
    HPR: tl.constexpr, ME: tl.constexpr,
    SWITCH: tl.constexpr, NS: tl.constexpr, BLOCK_W: tl.constexpr,
):
    """Own-heads half of `_lse_switch_merge_kernel`, overlapped with the
    cross-island INT8 transfer of partner heads."""
    hr = tl.program_id(0)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    block_off = (hr * W + c).to(tl.int64)

    peak = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[0], ME,
                       lse_ptr, h, row, hr, HPR, ROWS, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[s], ME,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[s], ME,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        pv = _lse_src_pv(half0, SLOT, SOFF, SWITCH[s], ME,
                         p_ptr, p_row_stride, p_head_stride,
                         h, row, hr, c, W, HPR, ME, BLOCK_W)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    mine_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    mine_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(mine_ptr + block_off, mine_out, mask=mask)
    tl.store(mine_lse_ptr + hr, mine_lse)


def lse_switch_merge_partner_int8(partials, lse_major, half1, *, rows, hpr, width,
                                  soff, lse_part, slot_stride, switch_ranks, me, partner,
                                  q, s, out_lse):
    """Partner-heads half of `lse_switch_merge_int8` (bit-identical output)."""
    switch = tuple(int(v) for v in switch_ranks)
    ns = len(switch)
    if ns < 1 or int(me) not in switch or len(set(switch)) != ns:
        raise ValueError(f"invalid switch_ranks {switch} for me={int(me)}")
    n = int(hpr) * int(rows)
    if partials.stride(2) != 1:
        partials = partials.contiguous()
    block = triton.next_power_of_2(width)
    _lse_switch_merge_partner_int8_kernel[(n,)](
        partials, partials.stride(0), partials.stride(1), lse_major,
        half1, int(slot_stride), int(soff), int(lse_part),
        q, s, out_lse,
        n, int(rows), int(width),
        HPR=int(hpr), ME=int(me), PARTNER=int(partner),
        SWITCH=switch, NS=ns, BLOCK_W=block)


def lse_switch_merge_mine_int8(partials, lse_major, half0, *, rows, hpr, width,
                               soff, lse_part, slot_stride, switch_ranks, me,
                               mine, mine_lse):
    """Own-heads half of `lse_switch_merge_int8` (bit-identical output)."""
    switch = tuple(int(v) for v in switch_ranks)
    ns = len(switch)
    if ns < 1 or int(me) not in switch or len(set(switch)) != ns:
        raise ValueError(f"invalid switch_ranks {switch} for me={int(me)}")
    n = int(hpr) * int(rows)
    if partials.stride(2) != 1:
        partials = partials.contiguous()
    block = triton.next_power_of_2(width)
    _lse_switch_merge_mine_int8_kernel[(n,)](
        partials, partials.stride(0), partials.stride(1), lse_major,
        half0, int(slot_stride), int(soff), int(lse_part),
        mine, mine_lse,
        n, int(rows), int(width),
        HPR=int(hpr), ME=int(me),
        SWITCH=switch, NS=ns, BLOCK_W=block)


# --------------------------------------------------------------------------
# Block-32 INT8 CE wire (`HY4_WIRE=int8_blk32`): one FP32 scale per 32
# elements (`288 B` vs `512 B` BF16 = 1.78x wire compression). Aligns cleanly
# with `[q_nope(192) | q_rope(64)]` (6 + 2 blocks) and `v_head_dim=256` (8
# blocks), eliminating cross-subvector outlier crushing (7x lower `q_nope`
# error than scalar per-row INT8).
# --------------------------------------------------------------------------
@triton.jit
def _dequant_slots_blk32_kernel(base_ptr, src_ptr, dst_ptr, out_ptr, N, W, SLOT, SOFF,
                                HPR, QROWS, NB_REAL, BLOCK_W: tl.constexpr, ROWS: tl.constexpr):
    k = tl.program_id(1)
    slot = tl.load(src_ptr + k).to(tl.int64)
    dst = tl.load(dst_ptr + k).to(tl.int64)
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, BLOCK_W)
    mask = (r[:, None] < N) & (c[None, :] < W)
    q_base = base_ptr + slot * SLOT
    q = tl.load(q_base + r[:, None].to(tl.int64) * W + c[None, :], mask=mask, other=0).to(tl.float32)
    s_base = (base_ptr + slot * SLOT + SOFF).to(tl.pointer_type(tl.float32))
    blk = c // 32
    sc = tl.load(s_base + r[:, None].to(tl.int64) * NB_REAL + blk[None, :], mask=mask, other=0.0)
    off = ((dst * HPR + r % HPR) * QROWS + r // HPR).to(tl.int64) * W
    tl.store(out_ptr + off[:, None] + c[None, :], (q * sc).to(tl.bfloat16), mask=mask)


def dequant_slots_int8_blk32(slots, sources, soff, n, width, out, dests, *, hpr, rows):
    """Dequantize block-32 INT8 gather slots straight into head-major
    `[world * hpr, rows, width]` BF16."""
    if int(width) % 32 != 0:
        raise ValueError(f"dequant_slots_int8_blk32 requires width % 32 == 0, got {width}")
    if int(hpr) * int(rows) != int(n):
        raise ValueError("dequant_slots_int8_blk32 requires hpr * rows == n")
    k = int(sources.numel())
    nb = int(width) // 32
    block_w = triton.next_power_of_2(width)
    rows_per_block = max(1, 4096 // block_w)
    _dequant_slots_blk32_kernel[(triton.cdiv(n, rows_per_block), k)](
        slots.view(torch.int8), sources, dests, out, int(n), int(width),
        int(slots.stride(0)), int(soff), int(hpr), int(rows), nb,
        BLOCK_W=block_w, ROWS=rows_per_block, num_warps=4)


@triton.jit
def _lse_quant_owners_blk32_kernel(x_ptr, sr, sh, owners_ptr, q_ptr, s_ptr,
                                   N, ROWS, HPR, W, NB_REAL,
                                   BLOCK_W: tl.constexpr, NB: tl.constexpr,
                                   ROWS_PER: tl.constexpr):
    k = tl.program_id(1)
    owner = tl.load(owners_ptr + k).to(tl.int64)
    r = tl.program_id(0) * ROWS_PER + tl.arange(0, ROWS_PER)
    c = tl.arange(0, BLOCK_W)
    mask = (r[:, None] < N) & (c[None, :] < W)
    h = r // ROWS
    row = r % ROWS
    head = owner * HPR + h
    x = tl.load(x_ptr + row[:, None].to(tl.int64) * sr
                + head[:, None].to(tl.int64) * sh + c[None, :],
                mask=mask, other=0.0).to(tl.float32)
    x_blk = tl.reshape(x, (ROWS_PER, NB, 32))
    amax = tl.max(tl.abs(x_blk), axis=2)
    scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q_blk = tl.minimum(tl.maximum(libdevice.rint(x_blk / scale[:, :, None]), -127.0), 127.0)
    q = tl.reshape(q_blk, (ROWS_PER, BLOCK_W))
    out_row = owner * N + r
    tl.store(q_ptr + out_row[:, None].to(tl.int64) * W + c[None, :], q.to(tl.int8), mask=mask)
    b = tl.arange(0, NB)
    smask = (r[:, None] < N) & (b[None, :] < NB_REAL)
    tl.store(s_ptr + out_row[:, None].to(tl.int64) * NB_REAL + b[None, :], scale, mask=smask)


def quant_owner_blocks_int8_blk32(x, owners, q_all, s_all, *, rows, hpr, width,
                                  owner_bounds=None):
    """Block-32 INT8 quantization of LSE forwarded owner blocks into
    `q_all [heads * rows, width]` int8 and `s_all [heads * rows, width // 32]` FP32."""
    if int(width) % 32 != 0:
        raise ValueError(f"quant_owner_blocks_int8_blk32 requires width % 32 == 0, got {width}")
    n = int(hpr) * int(rows)
    k = int(owners.numel())
    if k == 0:
        return
    if x.stride(2) != 1:
        x = x.contiguous()
    if owner_bounds is not None:
        lo, hi = int(owner_bounds[0]), int(owner_bounds[1])
    else:
        lo, hi = int(owners.min()), int(owners.max())
    if lo < 0 or (hi + 1) * int(hpr) > int(x.shape[1]):
        raise ValueError(f"owner blocks [{lo}..{hi}] outside x")
    block_w = triton.next_power_of_2(width)
    nb_real = int(width) // 32
    nb = block_w // 32
    rows_per = max(1, 4096 // block_w)
    _lse_quant_owners_blk32_kernel[(triton.cdiv(n, rows_per), k)](
        x, x.stride(0), x.stride(1), owners, q_all, s_all,
        n, int(rows), int(hpr), int(width), nb_real,
        BLOCK_W=block_w, NB=nb, ROWS_PER=rows_per, num_warps=4)


@triton.jit
def _lse_src_pv_blk32(base, SLOT, SOFF, src, owner,
                      p_ptr, p_row_stride, p_head_stride,
                      h, row, hr, c, W, NB_REAL,
                      HPR: tl.constexpr, SELF: tl.constexpr, BLOCK_W: tl.constexpr):
    if src == SELF:
        head = owner * HPR + h
        pv = tl.load(p_ptr + row * p_row_stride + head * p_head_stride + c,
                     mask=c < W, other=0.0).to(tl.float32)
    else:
        slot_q = (base + src * SLOT).to(tl.pointer_type(tl.int8))
        slot_s = (base + src * SLOT + SOFF).to(tl.pointer_type(tl.float32))
        qv = tl.load(slot_q + hr.to(tl.int64) * W + c, mask=c < W, other=0).to(tl.float32)
        sc = tl.load(slot_s + hr.to(tl.int64) * NB_REAL + (c // 32), mask=c < W, other=0.0)
        pv = tl.cast(qv * sc, tl.bfloat16).to(tl.float32)
    return pv


@triton.jit
def _lse_switch_merge_partner_int8_blk32_kernel(
    p_ptr, p_row_stride, p_head_stride, lse_ptr,
    half1, SLOT, SOFF, LOFF,
    q_ptr, s_ptr, out_lse_ptr,
    N, ROWS, W, NB_REAL,
    HPR: tl.constexpr, ME: tl.constexpr, PARTNER: tl.constexpr,
    SWITCH: tl.constexpr, NS: tl.constexpr, BLOCK_W: tl.constexpr, NB: tl.constexpr,
):
    hr = tl.program_id(0)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    block_off = (hr * W + c).to(tl.int64)

    peak = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[0], PARTNER,
                       lse_ptr, h, row, hr, HPR, ROWS, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[s], PARTNER,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv(half1, SLOT, SOFF, LOFF, SWITCH[s], PARTNER,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        pv = _lse_src_pv_blk32(half1, SLOT, SOFF, SWITCH[s], PARTNER,
                               p_ptr, p_row_stride, p_head_stride,
                               h, row, hr, c, W, NB_REAL, HPR, ME, BLOCK_W)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    theirs_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    theirs_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(out_lse_ptr + hr, theirs_lse)
    x = tl.where(mask, tl.cast(theirs_out, tl.bfloat16).to(tl.float32), 0.0)
    x_blk = tl.reshape(x, (NB, 32))
    amax = tl.max(tl.abs(x_blk), axis=1)
    scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q_blk = tl.minimum(tl.maximum(libdevice.rint(x_blk / scale[:, None]), -127.0), 127.0)
    q = tl.reshape(q_blk, (BLOCK_W,))
    tl.store(q_ptr + block_off, q.to(tl.int8), mask=mask)
    b = tl.arange(0, NB)
    tl.store(s_ptr + hr.to(tl.int64) * NB_REAL + b, scale, mask=b < NB_REAL)


@triton.jit
def _lse_switch_merge_mine_int8_blk32_kernel(
    p_ptr, p_row_stride, p_head_stride, lse_ptr,
    half0, SLOT, SOFF, LOFF,
    mine_ptr, mine_lse_ptr,
    N, ROWS, W, NB_REAL,
    HPR: tl.constexpr, ME: tl.constexpr,
    SWITCH: tl.constexpr, NS: tl.constexpr, BLOCK_W: tl.constexpr,
):
    hr = tl.program_id(0)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    block_off = (hr * W + c).to(tl.int64)

    peak = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[0], ME,
                       lse_ptr, h, row, hr, HPR, ROWS, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[s], ME,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv(half0, SLOT, SOFF, LOFF, SWITCH[s], ME,
                         lse_ptr, h, row, hr, HPR, ROWS, ME)
        pv = _lse_src_pv_blk32(half0, SLOT, SOFF, SWITCH[s], ME,
                               p_ptr, p_row_stride, p_head_stride,
                               h, row, hr, c, W, NB_REAL, HPR, ME, BLOCK_W)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    mine_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    mine_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(mine_ptr + block_off, mine_out, mask=mask)
    tl.store(mine_lse_ptr + hr, mine_lse)


@triton.jit
def _lse_final_merge_int8_blk32_kernel(
    mine4_ptr, mine4_lse_ptr, base0, SLOT, SOFF, LOFF,
    out_ptr, out_lse_ptr, N, ROWS, W, NB_REAL,
    HPR: tl.constexpr, PARTNER: tl.constexpr, BLOCK_W: tl.constexpr,
):
    hr = tl.program_id(0)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    l0 = tl.load(mine4_lse_ptr + hr)
    p0 = tl.load(mine4_ptr + hr.to(tl.int64) * W + c, mask=mask, other=0.0)
    slot_q = (base0 + PARTNER * SLOT).to(tl.pointer_type(tl.int8))
    slot_s = (base0 + PARTNER * SLOT + SOFF).to(tl.pointer_type(tl.float32))
    slot_l = (base0 + PARTNER * SLOT + LOFF).to(tl.pointer_type(tl.float32))
    l1 = tl.load(slot_l + hr)
    qv = tl.load(slot_q + hr.to(tl.int64) * W + c, mask=mask, other=0).to(tl.float32)
    sc = tl.load(slot_s + hr.to(tl.int64) * NB_REAL + (c // 32), mask=mask, other=0.0)
    p1 = tl.cast(qv * sc, tl.bfloat16).to(tl.float32)
    out, lse = _lse_merge2_fp32(l0, l1, p0, p1, BLOCK_W)
    tl.store(out_ptr + (row * HPR + h).to(tl.int64) * W + c,
             tl.cast(out, tl.bfloat16), mask=mask)
    tl.store(out_lse_ptr + row * HPR + h, lse)


def lse_switch_merge_partner_int8_blk32(partials, lse_major, half1, *, rows, hpr, width,
                                        soff, lse_part, slot_stride, switch_ranks, me, partner,
                                        q, s, out_lse):
    """Block-32 INT8 partner-heads phase-1 switch merge."""
    if int(width) % 32 != 0:
        raise ValueError(f"lse_switch_merge_partner_int8_blk32 requires width % 32 == 0, got {width}")
    switch = tuple(int(v) for v in switch_ranks)
    ns = len(switch)
    if ns < 1 or int(me) not in switch or len(set(switch)) != ns:
        raise ValueError(f"invalid switch_ranks {switch} for me={int(me)}")
    n = int(hpr) * int(rows)
    if partials.stride(2) != 1:
        partials = partials.contiguous()
    block = triton.next_power_of_2(width)
    nb_real = int(width) // 32
    _lse_switch_merge_partner_int8_blk32_kernel[(n,)](
        partials, partials.stride(0), partials.stride(1), lse_major,
        half1, int(slot_stride), int(soff), int(lse_part),
        q, s, out_lse,
        n, int(rows), int(width), nb_real,
        HPR=int(hpr), ME=int(me), PARTNER=int(partner),
        SWITCH=switch, NS=ns, BLOCK_W=block, NB=block // 32)


def lse_switch_merge_mine_int8_blk32(partials, lse_major, half0, *, rows, hpr, width,
                                     soff, lse_part, slot_stride, switch_ranks, me,
                                     mine, mine_lse):
    """Block-32 INT8 own-heads phase-1 switch merge."""
    if int(width) % 32 != 0:
        raise ValueError(f"lse_switch_merge_mine_int8_blk32 requires width % 32 == 0, got {width}")
    switch = tuple(int(v) for v in switch_ranks)
    ns = len(switch)
    if ns < 1 or int(me) not in switch or len(set(switch)) != ns:
        raise ValueError(f"invalid switch_ranks {switch} for me={int(me)}")
    n = int(hpr) * int(rows)
    if partials.stride(2) != 1:
        partials = partials.contiguous()
    block = triton.next_power_of_2(width)
    nb_real = int(width) // 32
    _lse_switch_merge_mine_int8_blk32_kernel[(n,)](
        partials, partials.stride(0), partials.stride(1), lse_major,
        half0, int(slot_stride), int(soff), int(lse_part),
        mine, mine_lse,
        n, int(rows), int(width), nb_real,
        HPR=int(hpr), ME=int(me),
        SWITCH=switch, NS=ns, BLOCK_W=block)


def lse_final_merge_int8_blk32(mine4, mine4_lse, base0, *, rows, hpr, width,
                               soff, lse_part, slot_stride, partner, out, out_lse):
    """Block-32 INT8 phase-2 pair merge writing row-major `[rows, hpr, width]` BF16."""
    if int(width) % 32 != 0:
        raise ValueError(f"lse_final_merge_int8_blk32 requires width % 32 == 0, got {width}")
    n = int(hpr) * int(rows)
    block = triton.next_power_of_2(width)
    nb_real = int(width) // 32
    _lse_final_merge_int8_blk32_kernel[(n,)](
        mine4, mine4_lse, base0, int(slot_stride), int(soff), int(lse_part),
        out, out_lse, n, int(rows), int(width), nb_real,
        HPR=int(hpr), PARTNER=int(partner), BLOCK_W=block)


def lse_final_merge_int8(mine4, mine4_lse, base0, *, rows, hpr, width,
                         soff, lse_part, slot_stride, partner, out, out_lse):
    """N4a fused phase 2: `_lse_relay_int8`'s `dequant_rows_int8` +
    `torch.stack` + `_merge_head_major` + `.to(bf16).permute(1, 0, 2)` in one
    launch, writing the final row-major outputs directly."""
    n = int(hpr) * int(rows)
    block = triton.next_power_of_2(width)
    _lse_final_merge_kernel[(n,)](
        mine4, mine4_lse, base0, int(slot_stride), int(soff), int(lse_part),
        out, out_lse, n, int(rows), int(width),
        HPR=int(hpr), PARTNER=int(partner), BLOCK_W=block)


# --------------------------------------------------------------------------
# Exact BF16 CE gather (head-major) & fused exact BF16 LSE relay: removes all
# local staging copies / index_select / stack / final permute while keeping
# BF16 precision bit-identical to the unfused BF16 CE path.
# --------------------------------------------------------------------------
@triton.jit
def _copy_slots_bf16_head_major_kernel(base_ptr, src_ptr, out_ptr, N, W, SLOT_BYTES,
                                       HPR, QROWS, BLOCK_W: tl.constexpr, ROWS: tl.constexpr):
    k = tl.program_id(1)
    slot = tl.load(src_ptr + k).to(tl.int64)
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, BLOCK_W)
    mask = (r[:, None] < N) & (c[None, :] < W)
    src_base = (base_ptr + slot * SLOT_BYTES).to(tl.pointer_type(tl.bfloat16))
    val = tl.load(src_base + r[:, None].to(tl.int64) * W + c[None, :], mask=mask, other=0.0)
    off = ((slot * HPR + r % HPR) * QROWS + r // HPR).to(tl.int64) * W
    tl.store(out_ptr + off[:, None] + c[None, :], val, mask=mask)


def copy_slots_bf16_head_major(slots, sources, n, width, out, *, hpr, rows):
    """Copy `[world, gather_slot]` BF16 slots straight into contiguous
    head-major `[world * hpr, rows, width]` BF16 in one launch."""
    k = int(sources.numel())
    rows_per_block = max(1, 4096 // triton.next_power_of_2(width))
    _copy_slots_bf16_head_major_kernel[(triton.cdiv(n, rows_per_block), k)](
        slots.view(torch.int8), sources, out, int(n), int(width), int(slots.stride(0)),
        int(hpr), int(rows), BLOCK_W=triton.next_power_of_2(width),
        ROWS=rows_per_block, num_warps=4)


@triton.jit
def _lse_src_lv_bf16(base, SLOT, LOFF, src, owner, lse_ptr, h, row, hr, ROWS,
                     HPR: tl.constexpr, SELF: tl.constexpr):
    if src == SELF:
        head = owner * HPR + h
        lv = tl.load(lse_ptr + head * ROWS + row)
    else:
        slot_l = (base + src * SLOT + LOFF).to(tl.pointer_type(tl.float32))
        lv = tl.load(slot_l + hr)
    return lv


@triton.jit
def _lse_src_pv_bf16(base, SLOT, src, owner, hm_ptr, h, row, hr, c, W, ROWS,
                     HPR: tl.constexpr, SELF: tl.constexpr):
    if src == SELF:
        head = owner * HPR + h
        pv = tl.load(hm_ptr + (head * ROWS + row).to(tl.int64) * W + c,
                     mask=c < W, other=0.0).to(tl.float32)
    else:
        slot_p = (base + src * SLOT).to(tl.pointer_type(tl.bfloat16))
        pv = tl.load(slot_p + hr.to(tl.int64) * W + c,
                     mask=c < W, other=0.0).to(tl.float32)
    return pv


@triton.jit
def _lse_switch_merge_bf16_kernel(hm_ptr, lse_ptr, half0, half1, SLOT, LOFF,
                                  mine_ptr, mine_lse_ptr, out4_ptr, out4_lse_ptr,
                                  ROWS, W, HPR: tl.constexpr, ME: tl.constexpr,
                                  PARTNER: tl.constexpr, SWITCH: tl.constexpr,
                                  NS: tl.constexpr, BLOCK_W: tl.constexpr):
    """Exact BF16 phase-1 switch merge: merges own heads -> FP32 `mine` and
    partner heads -> BF16 `out4` in SWITCH source order in one launch."""
    hr = tl.program_id(0).to(tl.int64)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    block_off = hr * W + c

    peak = _lse_src_lv_bf16(half0, SLOT, LOFF, SWITCH[0], ME,
                            lse_ptr, h, row, hr, ROWS, HPR, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv_bf16(half0, SLOT, LOFF, SWITCH[s], ME,
                              lse_ptr, h, row, hr, ROWS, HPR, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv_bf16(half0, SLOT, LOFF, SWITCH[s], ME,
                              lse_ptr, h, row, hr, ROWS, HPR, ME)
        pv = _lse_src_pv_bf16(half0, SLOT, SWITCH[s], ME,
                              hm_ptr, h, row, hr, c, W, ROWS, HPR, ME)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    mine_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    mine_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(mine_ptr + block_off, mine_out, mask=mask)
    tl.store(mine_lse_ptr + hr, mine_lse)

    peak = _lse_src_lv_bf16(half1, SLOT, LOFF, SWITCH[0], PARTNER,
                            lse_ptr, h, row, hr, ROWS, HPR, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv_bf16(half1, SLOT, LOFF, SWITCH[s], PARTNER,
                              lse_ptr, h, row, hr, ROWS, HPR, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv_bf16(half1, SLOT, LOFF, SWITCH[s], PARTNER,
                              lse_ptr, h, row, hr, ROWS, HPR, ME)
        pv = _lse_src_pv_bf16(half1, SLOT, SWITCH[s], PARTNER,
                              hm_ptr, h, row, hr, c, W, ROWS, HPR, ME)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    theirs_out = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    theirs_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    tl.store(out4_ptr + block_off, tl.cast(theirs_out, tl.bfloat16), mask=mask)
    tl.store(out4_lse_ptr + hr, theirs_lse)


@triton.jit
def _lse_final_merge_bf16_kernel(mine4_ptr, mine4_lse_ptr, base0, SLOT, LOFF,
                                 out_ptr, out_lse_ptr, ROWS, W,
                                 HPR: tl.constexpr, PARTNER: tl.constexpr, BLOCK_W: tl.constexpr):
    """Exact BF16 phase-2 pair merge straight to row-major `[rows, hpr, width]` BF16."""
    hr = tl.program_id(0).to(tl.int64)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    l0 = tl.load(mine4_lse_ptr + hr)
    p0 = tl.load(mine4_ptr + hr * W + c, mask=mask, other=0.0)
    slot_p = (base0 + PARTNER * SLOT).to(tl.pointer_type(tl.bfloat16))
    slot_l = (base0 + PARTNER * SLOT + LOFF).to(tl.pointer_type(tl.float32))
    l1 = tl.load(slot_l + hr)
    p1 = tl.load(slot_p + hr * W + c, mask=mask, other=0.0).to(tl.float32)
    out, lse = _lse_merge2_fp32(l0, l1, p0, p1, BLOCK_W)
    tl.store(out_ptr + (row * HPR + h) * W + c, tl.cast(out, tl.bfloat16), mask=mask)
    tl.store(out_lse_ptr + row * HPR + h, lse)


def lse_switch_merge_bf16(head_major, lse_major, half0, half1, *, rows, hpr, width,
                          lse_part, slot_stride, switch_ranks, me, partner,
                          mine, mine_lse, out4, out4_lse):
    """Fused exact BF16 phase-1 switch merge (bit-identical to unfused BF16 relay)."""
    switch = tuple(int(v) for v in switch_ranks)
    ns = len(switch)
    if ns < 1 or int(me) not in switch or len(set(switch)) != ns:
        raise ValueError(f"invalid switch_ranks {switch} for me={int(me)}")
    n = int(hpr) * int(rows)
    if not head_major.is_contiguous():
        head_major = head_major.contiguous()
    block = triton.next_power_of_2(width)
    _lse_switch_merge_bf16_kernel[(n,)](
        head_major, lse_major, half0, half1, int(slot_stride), int(lse_part),
        mine, mine_lse, out4, out4_lse,
        int(rows), int(width), HPR=int(hpr), ME=int(me), PARTNER=int(partner),
        SWITCH=switch, NS=ns, BLOCK_W=block)


@triton.jit
def _lse_switch_merge_one_bf16_kernel(
    hm_ptr, lse_ptr, half_base, SLOT, LOFF,
    out_ptr, out_lse_ptr,
    ROWS, W, HPR: tl.constexpr, ME: tl.constexpr, TARGET: tl.constexpr,
    SWITCH: tl.constexpr, NS: tl.constexpr, BLOCK_W: tl.constexpr, OUT_BF16: tl.constexpr,
):
    """Exact BF16 phase-1 switch merge for one target head shard (either partner
    `out4` in BF16 or own `mine` in FP32) so cross-island transfer overlaps own merge."""
    hr = tl.program_id(0).to(tl.int64)
    h = hr // ROWS
    row = hr % ROWS
    c = tl.arange(0, BLOCK_W)
    mask = c < W
    block_off = hr * W + c
    peak = _lse_src_lv_bf16(half_base, SLOT, LOFF, SWITCH[0], TARGET,
                            lse_ptr, h, row, hr, ROWS, HPR, ME)
    for s in tl.static_range(1, NS):
        lv = _lse_src_lv_bf16(half_base, SLOT, LOFF, SWITCH[s], TARGET,
                              lse_ptr, h, row, hr, ROWS, HPR, ME)
        peak = tl.maximum(peak, lv)
    finite = (peak == peak) & (peak != float("inf")) & (peak != float("-inf"))
    peak = tl.where(finite, peak, 0.0)
    total = 0.0
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for s in tl.static_range(NS):
        lv = _lse_src_lv_bf16(half_base, SLOT, LOFF, SWITCH[s], TARGET,
                              lse_ptr, h, row, hr, ROWS, HPR, ME)
        pv = _lse_src_pv_bf16(half_base, SLOT, SWITCH[s], TARGET,
                              hm_ptr, h, row, hr, c, W, ROWS, HPR, ME)
        w = libdevice.exp2(libdevice.sub_rn(lv, peak))
        total = libdevice.add_rn(total, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(pv, w))
    seen = total > 0
    safe = tl.maximum(total, 1e-30)
    out_val = tl.where(seen, libdevice.div_rn(acc, safe), 0.0)
    out_lse = tl.where(seen, libdevice.add_rn(peak, libdevice.log2(safe)), float("-inf"))
    if OUT_BF16:
        tl.store(out_ptr + block_off, tl.cast(out_val, tl.bfloat16), mask=mask)
    else:
        tl.store(out_ptr + block_off, out_val, mask=mask)
    tl.store(out_lse_ptr + hr, out_lse)


def lse_switch_merge_one_bf16(head_major, lse_major, half_base, *, rows, hpr, width,
                              lse_part, slot_stride, switch_ranks, me, target,
                              out, out_lse, out_bf16):
    """Exact BF16 single-target phase-1 switch merge (bit-identical to `lse_switch_merge_bf16`)."""
    switch = tuple(int(v) for v in switch_ranks)
    ns = len(switch)
    if ns < 1 or int(me) not in switch or len(set(switch)) != ns:
        raise ValueError(f"invalid switch_ranks {switch} for me={int(me)}")
    n = int(hpr) * int(rows)
    if not head_major.is_contiguous():
        head_major = head_major.contiguous()
    block = triton.next_power_of_2(width)
    _lse_switch_merge_one_bf16_kernel[(n,)](
        head_major, lse_major, half_base, int(slot_stride), int(lse_part),
        out, out_lse, int(rows), int(width),
        HPR=int(hpr), ME=int(me), TARGET=int(target),
        SWITCH=switch, NS=ns, BLOCK_W=block, OUT_BF16=bool(out_bf16))


def lse_final_merge_bf16(mine4, mine4_lse, base0, *, rows, hpr, width,
                         lse_part, slot_stride, partner, out, out_lse):
    """Fused exact BF16 phase-2 pair merge writing row-major `[rows, hpr, width]` BF16."""
    n = int(hpr) * int(rows)
    block = triton.next_power_of_2(width)
    _lse_final_merge_bf16_kernel[(n,)](
        mine4, mine4_lse, base0, int(slot_stride), int(lse_part),
        out, out_lse, int(rows), int(width),
        HPR=int(hpr), PARTNER=int(partner), BLOCK_W=block)


# --------------------------------------------------------------------------
# Exact IEEE FP32 router GEMV reading native BF16 router weights directly
# (halves weight bandwidth vs FP32 cache, eliminates x.float() launch).
# --------------------------------------------------------------------------
@triton.jit
def _router_gemv_bf16_f32_kernel(
    x_ptr, w_ptr, out_ptr,
    M, K: tl.constexpr, E: tl.constexpr,
    x_sr, w_se, out_sr,
    BM: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr,
):
    mb = tl.program_id(0)
    eb = tl.program_id(1)
    r0 = mb * BM
    e = eb * BE + tl.arange(0, BE)
    emask = e < E
    if BM == 1:
        a0 = tl.zeros((BE,), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            w = tl.load(w_ptr + e[:, None].to(tl.int64) * w_se + k[None, :],
                        mask=emask[:, None], other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + r0.to(tl.int64) * x_sr + k).to(tl.float32)
            a0 += tl.sum(w * x0[None, :], axis=1)
        tl.store(out_ptr + r0.to(tl.int64) * out_sr + e, a0, mask=emask)
    else:
        a0 = tl.zeros((BE,), dtype=tl.float32)
        a1 = tl.zeros((BE,), dtype=tl.float32)
        a2 = tl.zeros((BE,), dtype=tl.float32)
        a3 = tl.zeros((BE,), dtype=tl.float32)
        m1 = (r0 + 1) < M
        m2 = (r0 + 2) < M
        m3 = (r0 + 3) < M
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            w = tl.load(w_ptr + e[:, None].to(tl.int64) * w_se + k[None, :],
                        mask=emask[:, None], other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + r0.to(tl.int64) * x_sr + k).to(tl.float32)
            x1 = tl.load(x_ptr + (r0 + 1).to(tl.int64) * x_sr + k, mask=m1, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + (r0 + 2).to(tl.int64) * x_sr + k, mask=m2, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + (r0 + 3).to(tl.int64) * x_sr + k, mask=m3, other=0.0).to(tl.float32)
            a0 += tl.sum(w * x0[None, :], axis=1)
            a1 += tl.sum(w * x1[None, :], axis=1)
            a2 += tl.sum(w * x2[None, :], axis=1)
            a3 += tl.sum(w * x3[None, :], axis=1)
        tl.store(out_ptr + r0.to(tl.int64) * out_sr + e, a0, mask=emask)
        if m1:
            tl.store(out_ptr + (r0 + 1).to(tl.int64) * out_sr + e, a1, mask=emask)
        if m2:
            tl.store(out_ptr + (r0 + 2).to(tl.int64) * out_sr + e, a2, mask=emask)
        if m3:
            tl.store(out_ptr + (r0 + 3).to(tl.int64) * out_sr + e, a3, mask=emask)


def router_gemv_bf16_f32(x, w_bf16):
    """Exact IEEE FP32 router logits `[M, E]` from BF16 `x [M, K]` and BF16 `w [E, K]`."""
    M, K = (int(v) for v in x.shape)
    E = int(w_bf16.shape[0])
    if (not x.is_cuda or x.dtype != torch.bfloat16 or w_bf16.dtype != torch.bfloat16
            or x.stride(-1) != 1 or w_bf16.stride(-1) != 1 or K % 1024 != 0 or M < 1 or M > 24):
        return None
    out = torch.empty((M, E), dtype=torch.float32, device=x.device)
    bm = 1 if M <= 8 else 4
    be = 2
    _router_gemv_bf16_f32_kernel[(triton.cdiv(M, bm), triton.cdiv(E, be))](
        x, w_bf16, out, M, K, E, x.stride(0), w_bf16.stride(0), out.stride(0),
        BM=bm, BE=be, BK=1024, num_warps=4)
    return out


# --------------------------------------------------------------------------
# Fast [R, H, D] -> [H, R, D] BF16 transpose for prefill expand_partials.
# --------------------------------------------------------------------------
@triton.jit
def _transpose_rhd_to_hrd_kernel(x_ptr, out_ptr, R, H, D: tl.constexpr,
                                 x_sr, x_sh, BLOCK_R: tl.constexpr):
    h = tl.program_id(0).to(tl.int64)
    rb = tl.program_id(1)
    r = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    d = tl.arange(0, D)
    rm = r < R
    vals = tl.load(x_ptr + r[:, None].to(tl.int64) * x_sr + h * x_sh + d[None, :],
                   mask=rm[:, None], other=0)
    tl.store(out_ptr + (h * R + r[:, None].to(tl.int64)) * D + d[None, :],
             vals, mask=rm[:, None])


def transpose_rhd_to_hrd(x):
    """Bit-exact `[R, H, D] -> [H, R, D]` contiguous transpose for power-of-2 `D`."""
    R, H, D = (int(v) for v in x.shape)
    if not (x.is_cuda and x.stride(2) == 1 and D > 0 and (D & (D - 1)) == 0 and D <= 1024):
        return x.transpose(0, 1).contiguous()
    out = torch.empty((H, R, D), dtype=x.dtype, device=x.device)
    block_r = 16 if D >= 512 else 32
    _transpose_rhd_to_hrd_kernel[(H, triton.cdiv(R, block_r))](
        x, out, R, H, D, x.stride(0), x.stride(1), BLOCK_R=block_r, num_warps=4)
    return out


# --------------------------------------------------------------------------
# L2 weight prefetch (upstream pr130 pattern): warms contiguous weight storage
# into L2 on an auxiliary stream concurrently with PCIe collectives.
# --------------------------------------------------------------------------
@triton.jit
def _prefetch_weight_l2_kernel(words, word_count, sums,
                               BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    partial = tl.zeros((BLOCK,), dtype=tl.int64)
    step_stride = grid * BLOCK * UNROLL
    for base in range(block * BLOCK * UNROLL, word_count, step_stride):
        for step in tl.static_range(UNROLL):
            indices = base + step * BLOCK + lanes
            partial ^= tl.load(words + indices, mask=indices < word_count, other=0,
                               eviction_policy="evict_last")
    tl.store(sums + block, tl.sum(partial, axis=0))


@triton.jit
def _prefetch_weight_l2_2_kernel(w0, n0, w1, n1, sums,
                                 BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    partial = tl.zeros((BLOCK,), dtype=tl.int64)
    step_stride = grid * BLOCK * UNROLL
    for base in range(block * BLOCK * UNROLL, n0, step_stride):
        for step in tl.static_range(UNROLL):
            idx = base + step * BLOCK + lanes
            partial ^= tl.load(w0 + idx, mask=idx < n0, other=0, eviction_policy="evict_last")
    for base in range(block * BLOCK * UNROLL, n1, step_stride):
        for step in tl.static_range(UNROLL):
            idx = base + step * BLOCK + lanes
            partial ^= tl.load(w1 + idx, mask=idx < n1, other=0, eviction_policy="evict_last")
    tl.store(sums + block, tl.sum(partial, axis=0))


@triton.jit
def _prefetch_weight_l2_3_kernel(w0, n0, w1, n1, w2, n2, sums,
                                 BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    partial = tl.zeros((BLOCK,), dtype=tl.int64)
    step_stride = grid * BLOCK * UNROLL
    for base in range(block * BLOCK * UNROLL, n0, step_stride):
        for step in tl.static_range(UNROLL):
            idx = base + step * BLOCK + lanes
            partial ^= tl.load(w0 + idx, mask=idx < n0, other=0, eviction_policy="evict_last")
    for base in range(block * BLOCK * UNROLL, n1, step_stride):
        for step in tl.static_range(UNROLL):
            idx = base + step * BLOCK + lanes
            partial ^= tl.load(w1 + idx, mask=idx < n1, other=0, eviction_policy="evict_last")
    for base in range(block * BLOCK * UNROLL, n2, step_stride):
        for step in tl.static_range(UNROLL):
            idx = base + step * BLOCK + lanes
            partial ^= tl.load(w2 + idx, mask=idx < n2, other=0, eviction_policy="evict_last")
    tl.store(sums + block, tl.sum(partial, axis=0))


def _as_i64_words(tensor):
    if not (isinstance(tensor, torch.Tensor) and tensor.is_cuda and tensor.is_contiguous()):
        return None, 0
    n_words = (tensor.numel() * tensor.element_size()) // 8
    if n_words <= 0:
        return None, 0
    return tensor.reshape(-1).view(torch.uint8)[:n_words * 8].view(torch.int64), n_words


def prefetch_weight_l2(tensor, sums, *, programs=96):
    """Stream a contiguous CUDA weight tensor into L2 using `programs` CTAs."""
    words, n_words = _as_i64_words(tensor)
    if words is None or int(programs) <= 0:
        return
    _prefetch_weight_l2_kernel[(int(programs),)](
        words, n_words, sums, BLOCK=1024, UNROLL=4, num_warps=8)


def prefetch_weights_l2_multi(tensors, sums, *, programs=96):
    """Stream 1..3 contiguous CUDA weight tensors into L2 in a single kernel launch."""
    if int(programs) <= 0:
        return
    valid = []
    for t in tensors:
        w, n = _as_i64_words(t)
        if w is not None:
            valid.append((w, n))
    if not valid:
        return
    if len(valid) == 1:
        _prefetch_weight_l2_kernel[(int(programs),)](
            valid[0][0], valid[0][1], sums, BLOCK=1024, UNROLL=4, num_warps=8)
    elif len(valid) == 2:
        _prefetch_weight_l2_2_kernel[(int(programs),)](
            valid[0][0], valid[0][1], valid[1][0], valid[1][1], sums,
            BLOCK=1024, UNROLL=4, num_warps=8)
    elif len(valid) == 3:
        _prefetch_weight_l2_3_kernel[(int(programs),)](
            valid[0][0], valid[0][1], valid[1][0], valid[1][1], valid[2][0], valid[2][1], sums,
            BLOCK=1024, UNROLL=4, num_warps=8)
    else:
        for w, n in valid:
            _prefetch_weight_l2_kernel[(int(programs),)](
                w, n, sums, BLOCK=1024, UNROLL=4, num_warps=8)


# --------------------------------------------------------------------------
# Fused DFly2 sparse index builder: compacts tapped target history + appends
# rank-owned causal block slots in one launch per (request, block step).
# --------------------------------------------------------------------------
@triton.jit
def _dfly_build_sparse_indices_kernel(hist_local_ptr, hist_count_ptr,
                                      row_ids_ptr, anchors_ptr,
                                      row_base_ptr, row_cap_ptr,
                                      out_sel_ptr, out_cnt_ptr,
                                      T, DRAFT_TOPK, WORLD, RANK,
                                      W: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // W
    j = pid % W
    row = tl.load(row_ids_ptr + b).to(tl.int64)
    anchor = tl.load(anchors_ptr + b).to(tl.int64)
    rbase = tl.load(row_base_ptr + row).to(tl.int64)
    rcap = tl.load(row_cap_ptr + row).to(tl.int64)
    hcnt_raw = tl.load(hist_count_ptr + row).to(tl.int32)

    i = tl.arange(0, BLOCK_T)
    in_t = i < T
    hloc = tl.load(hist_local_ptr + row * T + i, mask=in_t, other=-1)
    h_valid = in_t & (i < hcnt_raw) & (hloc >= 0) & (hloc.to(tl.int64) < rcap)
    h_pos = tl.cumsum(h_valid.to(tl.int32), axis=0) - 1
    h_cnt = tl.sum(h_valid.to(tl.int32))
    h_slot = (rbase + hloc.to(tl.int64)).to(tl.int32)
    out_row = out_sel_ptr + pid * DRAFT_TOPK
    tl.store(out_row + h_pos, h_slot, mask=h_valid & (h_pos < DRAFT_TOPK))

    cur = h_cnt
    for m in tl.static_range(W):
        pos = anchor + m
        pos_c = tl.maximum(pos, 0)
        loc = pos_c // WORLD
        own = (m <= j) & (pos >= 0) & ((pos_c % WORLD) == RANK) & (loc < rcap)
        tl.store(out_row + cur, (rbase + loc).to(tl.int32), mask=own & (cur < DRAFT_TOPK))
        cur = cur + own.to(tl.int32)
    total = tl.minimum(cur, DRAFT_TOPK)
    tl.store(out_row + i, tl.full((BLOCK_T,), -1, tl.int32),
             mask=(i >= total) & (i < DRAFT_TOPK))
    tl.store(out_cnt_ptr + pid, total)


def dfly_build_sparse_indices(hist_local_plane, hist_count_plane, row_ids, anchors,
                              row_base_dev, row_cap_dev, *, query_width, draft_topk,
                              world, rank):
    """Fused sparse-mode DFly2 index builder (bit-identical to `DflyState.build_sparse_indices`)."""
    bs = int(row_ids.shape[0])
    W = int(query_width)
    T = int(hist_local_plane.shape[1])
    dt = int(draft_topk)
    out_sel = torch.empty((bs * W, dt), dtype=torch.int32, device=row_ids.device)
    out_cnt = torch.empty((bs * W,), dtype=torch.int32, device=row_ids.device)
    if bs * W == 0:
        return out_sel, out_cnt
    block_t = triton.next_power_of_2(max(T, dt, 1))
    _dfly_build_sparse_indices_kernel[(bs * W,)](
        hist_local_plane.contiguous(), hist_count_plane.contiguous(),
        row_ids.contiguous(), anchors.contiguous(),
        row_base_dev.contiguous(), row_cap_dev.contiguous(),
        out_sel, out_cnt, T, dt, int(world), int(rank),
        W=W, BLOCK_T=block_t, num_warps=8 if block_t >= 2048 else 4)
    return out_sel, out_cnt


# --------------------------------------------------------------------------
# SM120 b12x BF16 tensor-core GEMV and fused dual-output MoE input GEMV.
# Reuses one preallocated scratch/flags pair per device (serial layer loop;
# flags reset to zero inside each split-K launch before returning).
# --------------------------------------------------------------------------
_TC_GEMV_SCRATCH: dict = {}
_TC_GEMV_RETAINED: list = []
_TC_GEMV_COMPILED: dict = {}


def _tc_gemv_workspace(device, *, need_scratch, need_flags):
    key = torch.device(device)
    entry = _TC_GEMV_SCRATCH.get(key)
    if entry is not None and entry[0].numel() >= need_scratch and entry[1].numel() >= need_flags:
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    # Pre-size generously on first eager call so later decode, DFly2, and verify
    # captures (up to N <= 16384 flags, N <= 8192 split_k <= 12 M <= 32 scratch)
    # share one workspace without reallocating. Retain any superseded tensors so
    # earlier captured CUDA graphs never reference freed storage.
    if entry is not None:
        _TC_GEMV_RETAINED.append(entry)
    sc_n = max(int(need_scratch), 512 * 12 * 4 * 128)
    fl_n = max(int(need_flags), 1024)
    entry = (
        torch.empty((sc_n,), dtype=torch.float32, device=key),
        torch.zeros((fl_n,), dtype=torch.uint32, device=key),
    )
    _TC_GEMV_SCRATCH[key] = entry
    return entry


def tc_gemv_linear(x, weight, *, split_k=1, output_dtype="bfloat16"):
    """Run b12x `TensorCoreGemvKernel` for small-M BF16 linear `x @ weight.T`.
    Returns None when shapes, alignment, or CUDA-graph compilation state cannot use it."""
    if (not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or x.dim() != 2 or weight.dim() != 2 or x.stride(1) != 1 or weight.stride(1) != 1):
        return None
    rows, K = (int(v) for v in x.shape)
    N, wK = (int(v) for v in weight.shape)
    sk = int(split_k)
    if (rows < 1 or rows > 32 or wK != K or K % 64 != 0 or N % 16 != 0
            or (K // 64) % sk != 0 or x.data_ptr() % 16 != 0 or weight.data_ptr() % 16 != 0
            or x.stride(0) % 8 != 0 or weight.stride(0) % 8 != 0):
        return None
    max_rows = ((rows + 7) // 8) * 8
    ordinal = int(x.device.index or 0)
    ckey = ("single", ordinal, max_rows, sk, N, K, output_dtype)
    launcher = _TC_GEMV_COMPILED.get(ckey)
    if launcher is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            from b12x.gemm.bf16_gemv._tensor_core import compile_tc_projection
        except Exception:
            try:
                from flashinfer.experimental.b12x.gemm.bf16_gemv._tensor_core import compile_tc_projection
            except Exception:
                return None
        launcher = compile_tc_projection(ordinal, max_rows, sk, N, K, output_dtype)
        _TC_GEMV_COMPILED[ckey] = launcher
    n_blocks = (N + 15) // 16
    need_sc = max(1, n_blocks * sk * (max_rows // 8) * 128) if sk > 1 else 1
    need_fl = max(1, n_blocks) if sk > 1 else 1
    ws = _tc_gemv_workspace(x.device, need_scratch=need_sc, need_flags=need_fl)
    if ws is None:
        return None
    scratch, flags = ws
    out_dt = torch.float32 if output_dtype == "float32" else torch.bfloat16
    out = torch.empty((rows, N), dtype=out_dt, device=x.device)
    launcher(x, weight, out, scratch=scratch, flags=flags)
    return out


def dual_moe_tc_linear(x, w_shared_gu, w_router):
    """Fused single-launch MoE input projection via b12x `DualBf16TCGemvKernel`:
    returns `(shared_gate_up [M, N_a] BF16, router_logits [M, N_b] FP32)` or None."""
    if (not x.is_cuda or x.dtype != torch.bfloat16
            or w_shared_gu.dtype != torch.bfloat16 or w_router.dtype != torch.bfloat16
            or x.dim() != 2 or w_shared_gu.dim() != 2 or w_router.dim() != 2
            or x.stride(1) != 1 or w_shared_gu.stride(1) != 1 or w_router.stride(1) != 1):
        return None
    rows, K = (int(v) for v in x.shape)
    n_a, k_a = (int(v) for v in w_shared_gu.shape)
    n_b, k_b = (int(v) for v in w_router.shape)
    if (rows < 1 or rows > 32 or k_a != K or k_b != K or K % 64 != 0
            or n_a % 16 != 0 or n_b % 16 != 0
            or x.data_ptr() % 16 != 0 or w_shared_gu.data_ptr() % 16 != 0
            or w_router.data_ptr() % 16 != 0
            or x.stride(0) % 8 != 0 or w_shared_gu.stride(0) % 8 != 0
            or w_router.stride(0) % 8 != 0):
        return None
    max_rows = ((rows + 7) // 8) * 8
    chunks = K // 64
    pref = (3, 6, 4, 2, 1) if 9 <= rows <= 16 else (6, 4, 3, 2, 1)
    sk = next((s for s in pref if chunks % s == 0), 1)
    ordinal = int(x.device.index or 0)
    ckey = ("dual", ordinal, max_rows, sk, n_a, n_b, K)
    launcher = _TC_GEMV_COMPILED.get(ckey)
    if launcher is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            from b12x.gemm.bf16_gemv._dual_tc import compile_dual_tc_projection
        except Exception:
            try:
                from flashinfer.experimental.b12x.gemm.bf16_gemv._dual_tc import compile_dual_tc_projection
            except Exception:
                return None
        launcher = compile_dual_tc_projection(ordinal, max_rows, sk, n_a, n_b, K)
        _TC_GEMV_COMPILED[ckey] = launcher
    total_blocks = (n_a + 15) // 16 + (n_b + 15) // 16
    need_sc = total_blocks * sk * (max_rows // 8) * 128
    ws = _tc_gemv_workspace(x.device, need_scratch=need_sc, need_flags=total_blocks)
    if ws is None:
        return None
    scratch, flags = ws
    out_a = torch.empty((rows, n_a), dtype=torch.bfloat16, device=x.device)
    out_b = torch.empty((rows, n_b), dtype=torch.float32, device=x.device)
    launcher(x, w_shared_gu, w_router, out_a, out_b, scratch=scratch, flags=flags)
    return out_a, out_b


@triton.jit
def _dfly_record_capture_kernel(
    sel_ptr, cnt_ptr, base_ptr, cap_ptr,
    out_loc_ptr, out_cnt_ptr,
    sel_sr, out_sr,
    WORLD, RANK, WIDTH: tl.constexpr, IS_GLOBAL: tl.constexpr,
):
    """Fused DFly2 verify-selection compaction (global-to-local or physical-to-local)
    writing tightly packed rank-owned within-row offsets and counts in one launch."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, WIDTH)
    cnt = tl.load(cnt_ptr + row).to(tl.int32)
    base = tl.load(base_ptr + row).to(tl.int64)
    cap = tl.load(cap_ptr + row).to(tl.int64)
    s = tl.load(sel_ptr + row * sel_sr + cols).to(tl.int32)
    in_cnt = (cols < cnt) & (s >= 0)
    if IS_GLOBAL:
        pos = tl.where(in_cnt, s.to(tl.int64) - base, -1)
        pos_nn = tl.maximum(pos, 0)
        loc = pos_nn // WORLD
        rem = pos_nn - loc * WORLD
        valid = (pos >= 0) & (rem == RANK) & (loc < cap)
    else:
        loc = tl.where(in_cnt, s.to(tl.int64) - base, -1)
        valid = (loc >= 0) & (loc < cap)
    dst = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    out_cnt = tl.sum(valid.to(tl.int32), axis=0)
    tl.store(out_loc_ptr + row * out_sr + cols, tl.full((WIDTH,), -1, dtype=tl.int32))
    tl.debug_barrier()
    tl.store(out_loc_ptr + row * out_sr + dst.to(tl.int64), loc.to(tl.int32), mask=valid)
    tl.store(out_cnt_ptr + row, out_cnt)


def dfly_record_capture(selected, counts, base, caps, out_loc, out_cnt, *, world, rank, is_global):
    """Compact verify selections directly into `(out_loc, out_cnt)` in one Triton launch.
    Returns True if handled on CUDA, False when the caller should fall back to torch."""
    if (not selected.is_cuda or selected.dim() != 2 or out_loc.dim() != 2
            or selected.dtype != torch.int32 or out_loc.dtype != torch.int32
            or out_cnt.dtype != torch.int32
            or selected.stride(1) != 1 or out_loc.stride(1) != 1):
        return False
    rows, width = (int(v) for v in selected.shape)
    if (rows < 1 or width < 1 or (width & (width - 1)) != 0 or width > 4096
            or tuple(out_loc.shape) != (rows, width) or int(out_cnt.numel()) != rows):
        return False
    _dfly_record_capture_kernel[(rows,)](
        selected,
        counts.reshape(-1).contiguous(),
        base.reshape(-1).contiguous(),
        caps.reshape(-1).contiguous(),
        out_loc,
        out_cnt.reshape(-1),
        selected.stride(0), out_loc.stride(0),
        int(world), int(rank), WIDTH=width, IS_GLOBAL=bool(is_global and int(world) > 1),
        num_warps=4,
    )
    return True
