# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""P3 R0 gate: the h4 MoE wiring with CSF experts constructs, on CPU.

Two serve boots (2026-11-19 09:20 and 09:29, cards 5-12) died in construction
because nothing below a real boot reached the decode-op planning path:
- boot 1 (6ac4c8d0): `functional compressed experts require an arena
  preparation-release boundary` (decode ops planned without a ScratchArena);
- boot 2 (9598a030): `scratch binding declarations are frozen` (decode ops
  handed the wire arena after `FusedWireScratch.seal()` froze it).

This test drives the recipe's own wiring (`wire_routed_layers`, the block
`bootstrap.wire_operators` runs) through ignition's REAL `FusedRoutedExperts`,
`wire_decode_ops`, `PreparedRoutedExperts`, `register_finalizer` and
`ScratchArena`. Only the b12x boundary under them is stubbed: plan builders,
`declare`, `bind`, the scale-template helpers and the kernel call. That is
where the arena lifecycle lives, so both historical crashes reproduce here,
and the fix is pinned:
- CSF decode ops register on the live arena before the seal;
- after the seal the arena is finalized and its preparation releases run,
  so b12x `release_scale_templates` drops every layer's expanded CSF scale
  destinations before the serve sizes its KV pool;
- raw-scale wiring keeps its order and its workspace-free decode plans.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

CPU = torch.device("cpu")
HIDDEN, TOP_K, EXPERTS, CAPACITY = 8, 2, 4, 64


class FakePlan:
    """b12x execution plan: one uint8 workspace sized by the call capacity.

    Like b12x (`_tuning`: inline CSF decoding at >= 16 tokens and low expert
    occupancy), a CSF plan at 16..CAPACITY-1 rows decodes its scales INLINE
    and declares no scale storage; the others expand into three planes.
    """

    def __init__(self, max_tokens, events, csf):
        self.nbytes = 256 * max_tokens
        self.handle = f"plan-{max_tokens}"
        self.csf = csf
        self.inline = csf and 16 <= max_tokens < CAPACITY
        events.append(("plan", max_tokens))

    def scratch_specs(self):
        return [SimpleNamespace(shape=(self.nbytes,), dtype=torch.uint8, device=CPU,
                                nbytes=self.nbytes)]

    def request(self, *, name, prepare_call, benchmark_call, dependencies=()):
        return SimpleNamespace(name=name)


def scale_buffers(binding):
    """b12x `scale_buffers`: ([], planes) for an expanded CSF plan, else ([], [])."""
    plan = binding.plan
    if not plan.csf or plan.inline:
        return [], []
    return [], [torch.zeros((EXPERTS, 6)), torch.zeros((EXPERTS, 3)), torch.zeros((2,))]


class FakeScalePlan:
    def request(self, *, name, prepare_call, benchmark_call):
        return SimpleNamespace(name=name)


class Boundary:
    """Records what the stubbed b12x boundary saw."""

    def __init__(self):
        self.events = []                  # ("plan", rows) / ("seal",) / ("release", rows)
        self.released = []                # (experts, plan) per release_scale_templates call
        self.calls = 0
        self.storage = []                 # (plan handle, scale storage planes) per kernel call
        self.a4_calls = []                # (plan handle, a4_prefill) per kernel call

    def prepared_moe_out(self, a, weights, ids, output, scratch, scale_inputs, storage,
                         handle, input_scales_static, fast_math, activation_amax,
                         layer_idx, route_expert_map, output_expert_map, scales_expanded,
                         a4_prefill):
        self.calls += 1
        self.storage.append((handle, len(storage)))
        self.a4_calls.append((handle, bool(a4_prefill)))
        output.zero_()

    def release_scale_templates(self, experts, plan):
        self.events.append(("release", plan.nbytes // 256))
        self.released.append((experts, plan))


class FakePreparationSession:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture()
def boundary(monkeypatch):
    import b12x.moe.fused_moe._binding_ops as binding_ops
    import b12x.preparation
    import ignition.components.moe as components_moe
    from ignition.recipes.hy4.moe import FusedWireScratch

    record = Boundary()
    fused_moe = SimpleNamespace(
        plan_scale_expansion=lambda experts, **kwargs: FakeScalePlan(),
        plan_execution=lambda *, capacity, experts, **kwargs: FakePlan(
            capacity.max_tokens, record.events, experts.has_csf_blocks),
        ExecutionCapacity=lambda **kwargs: SimpleNamespace(**kwargs),
        RoutingSpec=lambda **kwargs: SimpleNamespace(**kwargs),
        bind=lambda plan, **kwargs: SimpleNamespace(plan=plan),
    )
    monkeypatch.setattr(components_moe, "fused_moe", fused_moe)
    monkeypatch.setattr(components_moe, "declare", lambda session, requests, **kwargs: None)
    monkeypatch.setattr(binding_ops, "materialize_scale_templates", lambda experts: None)
    monkeypatch.setattr(binding_ops, "scale_buffers", scale_buffers)
    monkeypatch.setattr(binding_ops, "release_weight_views", lambda impl: None)
    monkeypatch.setattr(binding_ops, "release_scale_templates", record.release_scale_templates)
    monkeypatch.setattr(binding_ops, "prepared_moe_out", record.prepared_moe_out)
    monkeypatch.setattr(b12x.preparation, "PreparationSession", FakePreparationSession)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    seal = FusedWireScratch.seal

    def recorded_seal(scratch):
        record.events.append(("seal",))
        seal(scratch)

    monkeypatch.setattr(FusedWireScratch, "seal", recorded_seal)
    monkeypatch.setenv("HY4_MOE_DECODE_OP", "1,4,16")        # 16: an inline-CSF plan
    for name in ("HY4_MOE_DECODE_ENV_ALT", "HY4_MOE_A4", "HY4_MOE_CALIBRATE",
                 "HY4_MOE_AUTOTUNE", "HY4_MOE_DETERMINISTIC"):
        monkeypatch.delenv(name, raising=False)
    return record


def _experts(csf):
    impl = SimpleNamespace(**{field: torch.zeros(1) for field in (
        "w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
        "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale")},
        representation=None, nvfp4_csf=None)
    return SimpleNamespace(_impl=impl, has_csf_blocks=csf, num_experts=EXPERTS,
                           plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="group")))


def _layers(csf, count=3, a4_prefill=False):
    from ignition.recipes.hy4.moe import FusedRoutedExperts

    layers = []
    for index in range(count):
        routed = FusedRoutedExperts(_experts(csf), hidden=HIDDEN, top_k=TOP_K, device=CPU,
                                    name=f"model.layers.{index + 1}.mlp.experts.fused",
                                    a4_prefill=a4_prefill)
        layers.append(SimpleNamespace(mlp=SimpleNamespace(routed=routed)))
    return layers


def _wire(layers):
    from ignition.recipes.hy4.moe import wire_routed_layers

    return wire_routed_layers(layers, device=CPU, capacity=CAPACITY, session="prepared")


def test_csf_wiring_constructs_with_the_decode_ops(boundary):
    layers = _layers(csf=True)
    session, scratch, small = _wire(layers)
    assert small is None
    for layer in layers:
        routed = layer.mlp.routed
        assert layer.mlp._prepared is routed
        assert sorted(routed.decode_ops) == [1, 4, 16]
        assert routed._decode_workspace is not None and len(routed._decode_storage) == 3
    # the decode ops planned on the LIVE arena: every plan precedes the seal
    events = boundary.events
    seal = events.index(("seal",))
    plans = [index for index, event in enumerate(events) if event[0] == "plan"]
    assert len(plans) == 4 * len(layers) and max(plans) < seal


def test_csf_inline_decode_plans_take_no_scale_storage(boundary):
    """b12x decodes CSF inline for some plans (no scale storage) and expands
    for others (GPU R2, 10:03: `the decode MoE ops disagree on their scale
    layouts`). The shared decode storage serves the expanded plans only."""
    from ignition.recipes.hy4.runtime import SWITCHES

    layers = _layers(csf=True)
    _wire(layers)
    routed = layers[0].mlp.routed
    assert routed.decode_ops[16].scale_layouts == ()
    assert routed.decode_ops[4].scale_layouts == routed.decode_ops[1].scale_layouts != ()
    before = SWITCHES.get("moe_decode_op")
    SWITCHES["moe_decode_op"] = "on"
    try:
        boundary.storage.clear()
        for rows in (1, 3, 10, 30):
            routed.forward(torch.zeros((rows, HIDDEN), dtype=torch.bfloat16),
                           torch.zeros((rows, TOP_K), dtype=torch.int64), torch.ones((rows, TOP_K)))
    finally:
        SWITCHES["moe_decode_op"] = before
    assert boundary.storage == [("plan-1", 3), ("plan-4", 3), ("plan-16", 0), (f"plan-{CAPACITY}", 3)]


def test_csf_wiring_releases_the_expanded_scale_templates(boundary):
    layers = _layers(csf=True)
    _, scratch, _ = _wire(layers)
    # every CSF op (prefill and both decode capacities, every layer)
    # registered its release and the arena ran them all, once, after the seal
    # — the serve sizes its KV pool after wiring returns, so the freed
    # expanded scale planes count toward it
    released = {(id(experts), plan.handle) for experts, plan in boundary.released}
    assert len(boundary.released) == len(released) == 4 * len(layers)
    assert released == {(id(layer.mlp.routed.experts), f"plan-{rows}")
                        for layer in layers for rows in (CAPACITY, 16, 4, 1)}
    events = boundary.events
    seal = events.index(("seal",))
    assert all(index > seal for index, event in enumerate(events) if event[0] == "release")
    assert scratch.arena.frozen and scratch.arena.nbytes == 0
    with pytest.raises(RuntimeError, match="released"):
        scratch.arena.register_preparation_release(lambda: None)
    # the ops keep serving: the main workspace view owns the arena's bytes
    routed = layers[0].mlp.routed
    assert routed._workspace.numel() == 256 * CAPACITY
    calls = boundary.calls
    routed.forward(torch.zeros((2, HIDDEN), dtype=torch.bfloat16),
                   torch.zeros((2, TOP_K), dtype=torch.int64), torch.ones((2, TOP_K)))
    assert boundary.calls == calls + 1


def test_raw_scale_wiring_keeps_its_order(boundary):
    layers = _layers(csf=False)
    _, scratch, _ = _wire(layers)
    for layer in layers:
        assert sorted(layer.mlp.routed.decode_ops) == [1, 4, 16]
        assert layer.mlp.routed._decode_storage == []
    # unchanged pre-CSF order: main plans, seal, then the decode plans; no
    # preparation release (nothing to release, the arena keeps its bytes)
    events = boundary.events
    seal = events.index(("seal",))
    assert [event for event in events[:seal] if event[0] == "plan"] == [("plan", CAPACITY)] * 3
    assert sorted(event[1] for event in events[seal + 1:]) == [1] * 3 + [4] * 3 + [16] * 3
    assert boundary.released == []
    assert scratch.arena.frozen and scratch.arena.nbytes > 0


def test_decode_ops_auto_occupancy_switches_at_six_rows(boundary, monkeypatch):
    """Default HY4_MOE_DECODE_ENV resolves B12X_W4A16_SMALL_M_OCCUPANCY=auto to
    1 CTA/SM for capacities <= 4 and 2 CTAs/SM for capacities >= 6, while an
    explicit HY4_MOE_DECODE_ENV override pins all capacities."""
    import os
    import ignition.components.moe as components_moe

    seen = {}
    orig_plan = components_moe.fused_moe.plan_execution

    def capture_plan(*, capacity, experts, **kwargs):
        seen[int(capacity.max_tokens)] = os.environ.get("B12X_W4A16_SMALL_M_OCCUPANCY")
        return orig_plan(capacity=capacity, experts=experts, **kwargs)

    monkeypatch.setattr(components_moe.fused_moe, "plan_execution", capture_plan)
    monkeypatch.delenv("HY4_MOE_DECODE_ENV", raising=False)
    monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
    _wire(_layers(csf=True, count=1))
    assert seen[1] == "1"
    assert seen[4] == "1"
    assert seen[16] == "2"
    assert "B12X_W4A16_SMALL_M_OCCUPANCY" not in os.environ

    seen.clear()
    monkeypatch.setenv("HY4_MOE_DECODE_ENV",
                       "B12X_W4A16_SMALL_M_SPLITK=1,B12X_W4A16_SMALL_M_OCCUPANCY=1")
    _wire(_layers(csf=True, count=1))
    assert seen[1] == "1" and seen[4] == "1" and seen[16] == "1"


def test_router_mm_prefill_bf16_switch_is_allowed():
    """`prefill_bf16` is a valid router_mm setting keeping decode on exact FP32/dual-TC."""
    from ignition.recipes.hy4 import runtime

    assert "prefill_bf16" in runtime.ALLOWED["router_mm"]
    assert "int8_blk32" in runtime.ALLOWED["wire"]


def test_rms_norm_out_parameter_matches_unfused():
    """`attention.rms_norm(..., out=...)` writes into a strided output view bit-identically."""
    from ignition.recipes.hy4.attention import rms_norm

    x = torch.randn(3, 16, dtype=torch.bfloat16)
    w = torch.randn(16, dtype=torch.bfloat16)
    ref = rms_norm(x, w, 1e-5)
    buf = torch.zeros(3, 32, dtype=torch.bfloat16)
    got = rms_norm(x, w, 1e-5, out=buf[:, :16])
    assert got is buf[:, :16] or torch.equal(got, ref)
    assert torch.equal(buf[:, :16], ref)
    assert torch.equal(buf[:, 16:], torch.zeros(3, 16, dtype=torch.bfloat16))


def test_tc_gemv_workspace_presizes_and_retains_superseded_buffers():
    """`_tc_gemv_workspace` covers DFly2/verify split-K flags up front and retains resized buffers."""
    from ignition.recipes.hy4 import fused_ops

    dev = torch.device("cpu")
    orig_scratch = fused_ops._TC_GEMV_SCRATCH.pop(dev, None)
    orig_ret_len = len(fused_ops._TC_GEMV_RETAINED)
    try:
        first = fused_ops._tc_gemv_workspace(dev, need_scratch=30720, need_flags=40)
        assert first is not None
        assert first[0].numel() >= 512 * 12 * 4 * 128
        assert first[1].numel() >= 1024
        # DFly2 eh_proj (384 flags) and verify o_proj (384 flags) reuse the same tensors.
        second = fused_ops._tc_gemv_workspace(dev, need_scratch=393216, need_flags=384)
        assert second is first
        # Even if a larger call ever triggers growth, the superseded pair stays retained.
        grown = fused_ops._tc_gemv_workspace(dev, need_scratch=first[0].numel(), need_flags=2048)
        assert grown is not first and grown[1].numel() >= 2048
        assert first in fused_ops._TC_GEMV_RETAINED[orig_ret_len:]
    finally:
        if orig_scratch is not None:
            fused_ops._TC_GEMV_SCRATCH[dev] = orig_scratch
        else:
            fused_ops._TC_GEMV_SCRATCH.pop(dev, None)
        del fused_ops._TC_GEMV_RETAINED[orig_ret_len:]


def test_a4_prefill_with_csf_keeps_decode_ops_and_releases_all_scales(boundary, monkeypatch):
    """Calibrated A4 prefill (`small_scratch`) still wires `HY4_MOE_DECODE_OP`
    so decode rows stay on small-M split-K A16 ops, intermediate rows use
    `small_op` A16, prefill rows use A4, and all arenas release scale templates."""
    from ignition.recipes.hy4.runtime import SWITCHES

    monkeypatch.setenv("HY4_MOE_A4_MIN_ROWS", "32")
    layers = _layers(csf=True, count=2, a4_prefill=True)
    _, scratch, small = _wire(layers)
    assert small is not None
    assert scratch.arena.frozen and scratch.arena.nbytes == 0
    assert small.arena.frozen and small.arena.nbytes == 0
    for layer in layers:
        routed = layer.mlp.routed
        assert routed.small_op is not None and routed.small_tokens == 32
        assert sorted(routed.decode_ops) == [1, 4, 16]
    # Every op across both arenas (CAPACITY, small=32, decode=16/4/1) released once.
    released = {(id(experts), plan.handle) for experts, plan in boundary.released}
    assert len(boundary.released) == len(released) == 5 * len(layers)
    assert released == {(id(layer.mlp.routed.experts), f"plan-{rows}")
                        for layer in layers for rows in (CAPACITY, 32, 16, 4, 1)}

    routed = layers[0].mlp.routed
    before = SWITCHES.get("moe_decode_op")
    SWITCHES["moe_decode_op"] = "on"
    try:
        boundary.a4_calls.clear()
        for rows in (1, 4, 16, 24, 48):
            routed.forward(torch.zeros((rows, HIDDEN), dtype=torch.bfloat16),
                           torch.zeros((rows, TOP_K), dtype=torch.int64), torch.ones((rows, TOP_K)))
    finally:
        SWITCHES["moe_decode_op"] = before
    assert boundary.a4_calls == [
        ("plan-1", False),
        ("plan-4", False),
        ("plan-16", False),
        ("plan-32", False),
        (f"plan-{CAPACITY}", True),
    ]


def test_int8_blk32_ce_kernels_match_reference_on_cuda():
    """Block-32 INT8 CE gather and partner-first LSE merge kernels reproduce
    per-32-element quantized reference arithmetic bit for bit on CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ignition.recipes.hy4 import fused_ops as F

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(11)
    rows, hpr, width, world = 32, 4, 256, 4
    nb = width // 32
    n = rows * hpr
    soff = ((n * width + 255) // 256) * 256
    sbytes = n * nb * 4
    g_slot = ((soff + sbytes + 255) // 256) * 256
    lse_part = ((n * width * 2 + 255) // 256) * 256
    slot_stride = lse_part + ((n * 4 + 255) // 256) * 256

    slots = torch.zeros((world, g_slot), dtype=torch.uint8, device=dev)
    ref_gather = torch.empty((world * hpr, rows, width), dtype=torch.bfloat16, device=dev)
    for rnk in range(world):
        loc = torch.randn((rows, hpr, width), generator=gen, device=dev, dtype=torch.bfloat16)
        loc[..., 192:] *= 8.0
        q_own = slots[rnk, :n * width].view(torch.int8).view(n * nb, 32)
        s_own = slots[rnk, soff:soff + sbytes].view(torch.float32)
        F.quant_rows_int8(loc.contiguous().view(n * nb, 32), q_own, s_own)
        dq = (q_own.float() * s_own.unsqueeze(-1)).to(torch.bfloat16).view(rows, hpr, width).permute(1, 0, 2)
        ref_gather[rnk * hpr:(rnk + 1) * hpr].copy_(dq)
    srcs = torch.arange(world, dtype=torch.int32, device=dev)
    got_gather = torch.empty_like(ref_gather)
    F.dequant_slots_int8_blk32(slots, srcs, soff, n, width, got_gather, srcs, hpr=hpr, rows=rows)
    assert torch.equal(got_gather, ref_gather)

    partials = torch.randn((rows, world * hpr, width), generator=gen, device=dev, dtype=torch.bfloat16)
    lse_major = torch.randn((world * hpr, rows), generator=gen, device=dev, dtype=torch.float32) * 2.0
    owners = torch.tensor([0, 2, 3], dtype=torch.int32, device=dev)
    q_all = torch.empty((world * hpr * rows, width), dtype=torch.int8, device=dev)
    s_all = torch.empty((world * hpr * rows, nb), dtype=torch.float32, device=dev)
    F.quant_owner_blocks_int8_blk32(partials, owners, q_all, s_all, rows=rows, hpr=hpr, width=width)
    for ow in owners.tolist():
        hm = partials[:, ow * hpr:(ow + 1) * hpr, :].permute(1, 0, 2).contiguous().view(n * nb, 32)
        qr = torch.empty((n * nb, 32), dtype=torch.int8, device=dev)
        sr = torch.empty((n * nb,), dtype=torch.float32, device=dev)
        F.quant_rows_int8(hm, qr, sr)
        assert torch.equal(q_all[ow * n:(ow + 1) * n], qr.view(n, width))
        assert torch.equal(s_all[ow * n:(ow + 1) * n], sr.view(n, nb))

    # Partner-first split INT8 LSE merge matches monolithic lse_switch_merge_int8 bit-for-bit.
    half0 = torch.zeros((world * slot_stride,), dtype=torch.int8, device=dev)
    half1 = torch.zeros((world * slot_stride,), dtype=torch.int8, device=dev)
    for hbuf in (half0, half1):
        sv = hbuf.view(world, slot_stride)
        for src in range(world):
            sv[src, :n * width].random_(-120, 120)
            sv[src, soff:soff + n * 4].view(torch.float32).fill_(0.04)
            sv[src, lse_part:lse_part + n * 4].view(torch.float32).uniform_(-4.0, 4.0)
    mine_ref = torch.empty((hpr, rows, width), dtype=torch.float32, device=dev)
    ml_ref = torch.empty((hpr, rows), dtype=torch.float32, device=dev)
    q_ref = torch.empty((n, width), dtype=torch.int8, device=dev)
    s_ref = torch.empty((n,), dtype=torch.float32, device=dev)
    ol_ref = torch.empty((hpr, rows), dtype=torch.float32, device=dev)
    F.lse_switch_merge_int8(partials, lse_major, half0, half1, rows=rows, hpr=hpr, width=width,
                            soff=soff, lse_part=lse_part, slot_stride=slot_stride,
                            switch_ranks=(0, 1), me=1, partner=3,
                            mine=mine_ref, mine_lse=ml_ref, q=q_ref, s=s_ref, out_lse=ol_ref)
    mine_got = torch.empty_like(mine_ref)
    ml_got = torch.empty_like(ml_ref)
    q_got = torch.empty_like(q_ref)
    s_got = torch.empty_like(s_ref)
    ol_got = torch.empty_like(ol_ref)
    F.lse_switch_merge_partner_int8(partials, lse_major, half1, rows=rows, hpr=hpr, width=width,
                                    soff=soff, lse_part=lse_part, slot_stride=slot_stride,
                                    switch_ranks=(0, 1), me=1, partner=3,
                                    q=q_got, s=s_got, out_lse=ol_got)
    F.lse_switch_merge_mine_int8(partials, lse_major, half0, rows=rows, hpr=hpr, width=width,
                                 soff=soff, lse_part=lse_part, slot_stride=slot_stride,
                                 switch_ranks=(0, 1), me=1, mine=mine_got, mine_lse=ml_got)
    assert torch.equal(mine_ref, mine_got) and torch.equal(ml_ref, ml_got)
    assert torch.equal(q_ref, q_got) and torch.equal(s_ref, s_got) and torch.equal(ol_ref, ol_got)
