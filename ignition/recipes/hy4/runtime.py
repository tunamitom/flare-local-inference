"""consult18 E4: runtime A/B switches for local-compute levers.

A lever that changes only per-rank compute (no collective shape, no plan) can
be judged inside ONE boot: the serve reads `HY4_AB_FILE` (a JSON object) at
the start of every request, on every rank, so alternating cells measure the
lever without the boot-to-boot spread. The harness rewrites the file only
between requests. Unknown keys or values raise: a typo must not silently
measure the default.
"""
import json
import os

ALLOWED = {
    "index_scores": ("fp32", "bf16"),
    # consult18 layer-wise tuned plans: the iHC boundary plans at prefill row
    # counts — "default" (IHC_TUNING[6144]) or "tuned" (the measured best of
    # iHC's own tuning space at 1,024 rows; decode always keeps the default).
    "ihc": ("default", "tuned"),
    # consult18 P1 (host-bound prefill): one-kernel, bit-exact replacements of
    # eager op chains (fused_ops.py).
    "fused_rope": ("off", "on"),
    "fused_merge": ("off", "on"),
    # exact host trims: fused RMSNorm tail, cached FP32 router weight/bias,
    # no probe-only sort when the probe is off.
    "host_trim": ("off", "on"),
    # one multi-flag wait launch per CE exchange instead of one per source
    "batched_waits": ("off", "on"),
    # per-lane CUDA graphs of the MLP block inside the overlap
    "graph_moe": ("off", "on"),
    # the overlap's comm token (one collective in flight per rank) vs per-lane
    # ordering (each lane's collectives in its own order on its own channels)
    "comm_token": ("on", "off"),
    # single-lane forwards (prefill tails / single chunks / decode) without host
    # reads: host geometry, host-side bounds, deferred selection checks
    # "decode": one-token steps only (the measured win: +2.3 % at 16k c1; the
    # host-bound prefill tail is 0.8 % slower sync-free)
    "sync_free": ("off", "decode", "on"),
    # consult18 P2: CUDA graphs of the one-row decode step (decode_graph.py);
    # "on" replays a captured step (lazily captured per indexer width bucket)
    # instead of launching ~10k kernels from the host per token.
    "decode_graph": ("off", "on"),
    # consult18 P2: iHC post_pre below PREFILL_MIN_ROWS rows over (row, chunk)
    # grids (fused_ops.ihc_post_pre_split; bit-identical, 6x at one row)
    "ihc_split": ("off", "on"),
    # consult18 P2: the sync-free scores-only selection in one launch per row
    # (fused_ops.scores_only_select; bit-identical, 16 vs 229 us per decode row)
    "sel_fused": ("off", "on"),
    # consult18 P2: graph decode steps gather the logits to rank 0 on the host
    # (the sampler's input) instead of an all-gather moved back to the device
    "root_logits": ("off", "on"),
    # consult18 P2: the MoE route in one launch (fused_ops.moe_route; bit-identical)
    "route_fused": ("off", "on"),
    # consult18 P2 (numerics class): decode rows through the decode-capacity MoE
    # op (FusedRoutedExperts.wire_decode_op; b12x small-M split-K schedule)
    "moe_decode_op": ("off", "on", "alt"),
    # consult18 P2: single-row prefill forwards of T tokens (T % world == 0,
    # T <= 512: the prompt's tail) replay a captured graph (DecodeGraphs.run_tail)
    "prefill_graph": ("off", "on"),
    # consult18 P3 timing probe (garbage results): CE gather/LSE at half bytes
    "wire_probe": ("off", "ce_half"),
    # consult18 P3 (numerics class): the CE head gather / LSE partials wire:
    # "bf16" lossless, "int8" (1 FP32 scale/row), "int8_blk32" (1 FP32 scale per
    # 32 elements, separating q_nope/q_rope and cutting error 7x at 1.78x wire).
    "wire": ("bf16", "int8", "int8_blk32"),
    # consult18 P4: greedy (temperature 0) requests decode by MTP speculation —
    # draft k tokens with the MTP block, verify k + 1 in one target forward
    # (spec.py; numerics class: the verify forward is a T-token forward)
    "spec": ("off", "on"),
    # consult18 P5: temperature-only sampled requests speculate too (exact
    # speculative sampling over the vocabulary shards, spec_sample.py)
    "spec_sample": ("off", "on"),
    # consult18 P6: the overlapped pair's host step order (= device comm-token
    # order): strict alternation, or the lane with less compute before its
    # next collective first
    "overlap_order": ("alternate", "short_first"),
    # consult18 P7: top-k / top-p sampled requests speculate (device filter)
    "spec_filter": ("off", "on"),
    # consult18 P9 (round 8): prefill absorb_queries writes the absorbed GEMM
    # straight into the [rows, heads, kv_lora + rope] query (no cat; exact)
    "absorb_out": ("cat", "direct"),
    # Router logits precision: "f32" uses FP32 GEMM everywhere; "prefill_bf16"
    # uses cuBLAS BF16-in / FP32-out tensor cores on prefill rows (> 32) while
    # decode rows stay on the exact FP32 / DualBf16TCGemv path; "bf16" uses the
    # BF16-in / FP32-out cuBLAS path on both prefill and decode.
    "router_mm": ("f32", "bf16", "prefill_bf16"),
    # consult18 P9: iHC post_pre chunk kernel with 8 rows per program at >= 512
    # rows (the chunk's fn vectors loaded once per 8 rows; bit-identical)
    "ihc_rows": ("1", "8"),
    # consult18 P11: the CE exchanges' streams at the device's highest priority
    "ce_priority": ("normal", "high"),
    # round 14: iHC post_pre collapse + input RMSNorm in one program per row at
    # >= 512 rows (fused_ops._ihc_pp_collapse_norm_kernel; bit-identical)
    "ihc_fuse": ("off", "on"),
    # round 15 (decode kernel diet, bit-identical): per-forward memos of the
    # indexer geometry and slot bases, direct single-group indexer logits,
    # in-place causal mask, the fused owned index-key store
    "diet_index": ("off", "on"),
    # round 15 (bit-identical): fused sigmoid gate, SwiGLU from the FP32 fold,
    # in-place route logits + int32 ids, constant cache lengths, the latent
    # written in place (no cat)
    "diet_glue": ("off", "on"),
    # round 15: the absorbed decode query written in place (W_UK GEMM into the
    # latent columns, rope into the last ones; no cat)
    "diet_absorb": ("off", "on"),
    # round 15: decode-family RMSNorm (<= 4 rows) in one launch, torch's own
    # mean tree emulated (fused_ops.rms_norm_tree; bit-identical)
    "rms_tree": ("off", "on"),
    # c8 campaign L8: RMSNorm over > 4 rows in one launch (FP32 tree sum in-kernel;
    # the 3-launch square / torch mean / tail path otherwise)
    "rms_rows": ("off", "on"),
    # c8 campaign L8: the short-context bypass selection (identical in every layer
    # of a forward) built once per forward, not per layer
    "short_memo": ("off", "on"),
    # c8 campaign L8: batched steps' record writes skip the identity index_select
    "kept_rows": ("off", "on"),
    # c8 campaign: the iHC boundary's chunk kernel with 2 rows per program at 2..511 rows
    "ihc_small": ("off", "on"),
    # round 15 (numerics class): decode W_UV expansion with BF16 operands and FP32
    # accumulation (attention.expand_output), no FP32 copies per step
    "expand_bf16": ("off", "on"),
    # round 15 (bit-identical): strided packed-projection slices, the fused gate
    # over strided expansions, the fused candidate pick, the identity latent
    # write, the indexer query's rope stored as FP32, the decode MoE output
    # left uninitialized (fully written by the op)
    "diet2": ("off", "on"),
    # round 15 (bit-identical): the indexer key prep (cast, LayerNorm with
    # ATen's mean / Welford trees, rope) in one launch for <= 8 rows
    "diet3": ("off", "on"),
    # round 15 (numerics class): decode W_UV expansion + sigmoid gate in one
    # launch (fused_ops.expand_gate; FP32 accumulation in Triton's order)
    "expand_gate": ("off", "on"),
    # round 16 (numerics class): the decode-family indexer scores in two launches
    # (fused_ops.index_scores_fused: FP32 products, Triton summation order)
    "index_fuse": ("off", "on"),
    # replicated short-context KV: the bypass attends local heads over all keys
    "short_kv": ("off", "on"),
    # N4a (NEON-LEVERS, bit-exact): the LSE relay's fused merge kernels
    # (exact BF16 and INT8) plus head-major BF16 CE gather.
    "lse_fuse": ("off", "on"),
    # RO=1 optimization switches (all exact BF16/FP32):
    "l2_prefetch": ("off", "on"),
    "bf16_pack_fuse": ("off", "decode", "on"),
    "sink_expand_fuse": ("off", "on"),
    "prefill_short_kv": ("off", "on"),
    "prefill_index_fuse": ("off", "on"),
    "fast_topk": ("off", "on"),
    "absorb_rope_fuse": ("off", "on"),
    "dual_moe_tc": ("off", "on"),
    "tc_gemv": ("off", "wk_only", "on"),
}
DEFAULTS = {"index_scores": "fp32",
            "ihc": os.environ.get("HY4_IHC") or "default",
            "fused_rope": os.environ.get("HY4_FUSED_ROPE") or "off",
            "fused_merge": os.environ.get("HY4_FUSED_MERGE") or "off",
            "host_trim": os.environ.get("HY4_HOST_TRIM") or "off",
            "batched_waits": os.environ.get("HY4_BATCHED_WAITS") or "off",
            "graph_moe": os.environ.get("HY4_GRAPH_MOE") or "off",
            "comm_token": os.environ.get("HY4_COMM_TOKEN") or "on",
            "sync_free": os.environ.get("HY4_SYNC_FREE") or "off",
            "decode_graph": os.environ.get("HY4_DECODE_GRAPH") or "off",
            "ihc_split": os.environ.get("HY4_IHC_SPLIT") or "off",
            "sel_fused": os.environ.get("HY4_SEL_FUSED") or "off",
            "root_logits": os.environ.get("HY4_ROOT_LOGITS") or "off",
            "route_fused": os.environ.get("HY4_ROUTE_FUSED") or "off",
            "moe_decode_op": os.environ.get("HY4_MOE_DECODE") or "off",
            "prefill_graph": os.environ.get("HY4_PREFILL_GRAPH") or "off",
            "wire_probe": "off",
            "wire": os.environ.get("HY4_WIRE") or "bf16",
            "spec": os.environ.get("HY4_SPEC") or "off",
            "spec_sample": os.environ.get("HY4_SPEC_SAMPLE") or "off",
            "overlap_order": os.environ.get("HY4_OVERLAP_ORDER") or "alternate",
            "spec_filter": os.environ.get("HY4_SPEC_FILTER") or "off",
            "absorb_out": os.environ.get("HY4_ABSORB_OUT") or "cat",
            "router_mm": os.environ.get("HY4_ROUTER_MM") or "f32",
            "ihc_rows": os.environ.get("HY4_IHC_ROWS") or "1",
            "ce_priority": os.environ.get("HY4_CE_PRIORITY") or "normal",
            "ihc_fuse": os.environ.get("HY4_IHC_FUSE") or "off",
            "diet_index": os.environ.get("HY4_DIET_INDEX") or "off",
            "diet_glue": os.environ.get("HY4_DIET_GLUE") or "off",
            "diet_absorb": os.environ.get("HY4_DIET_ABSORB") or "off",
            "rms_tree": os.environ.get("HY4_RMS_TREE") or "off",
            "rms_rows": os.environ.get("HY4_RMS_ROWS") or "off",
            "short_memo": os.environ.get("HY4_SHORT_MEMO") or "off",
            "kept_rows": os.environ.get("HY4_KEPT_ROWS") or "off",
            "ihc_small": os.environ.get("HY4_IHC_SMALL") or "off",
            "expand_bf16": os.environ.get("HY4_EXPAND_BF16") or "off",
            "diet2": os.environ.get("HY4_DIET2") or "off",
            "diet3": os.environ.get("HY4_DIET3") or "off",
            "expand_gate": os.environ.get("HY4_EXPAND_GATE") or "off",
            "index_fuse": os.environ.get("HY4_INDEX_FUSE") or "off",
            "short_kv": os.environ.get("HY4_SHORT_KV") or "off",
            "lse_fuse": os.environ.get("HY4_LSE_FUSE") or "off",
            "l2_prefetch": os.environ.get("HY4_L2_PREFETCH") or "on",
            "bf16_pack_fuse": os.environ.get("HY4_BF16_PACK_FUSE") or "off",
            "sink_expand_fuse": os.environ.get("HY4_SINK_EXPAND_FUSE") or "on",
            "prefill_short_kv": os.environ.get("HY4_PREFILL_SHORT_KV") or "on",
            "prefill_index_fuse": os.environ.get("HY4_PREFILL_INDEX_FUSE") or "on",
            "fast_topk": os.environ.get("HY4_FAST_TOPK") or "on",
            "absorb_rope_fuse": os.environ.get("HY4_ABSORB_ROPE_FUSE") or "on",
            "dual_moe_tc": os.environ.get("HY4_DUAL_MOE_TC") or "on",
            "tc_gemv": os.environ.get("HY4_TC_GEMV") or "on"}
for _key, _value in DEFAULTS.items():
    if _value not in ALLOWED[_key]:
        raise ValueError(f"runtime default {_key}={_value!r} must be one of {ALLOWED[_key]}")
SWITCHES = dict(DEFAULTS)


def load(path=None):
    """Refresh SWITCHES from the A/B file (no file: the defaults). Returns them."""
    path = path or os.environ.get("HY4_AB_FILE") or ""
    values = dict(DEFAULTS)
    if path and os.path.exists(path):
        with open(path) as fh:
            requested = json.load(fh)
        for key, value in requested.items():
            if key not in ALLOWED or value not in ALLOWED[key]:
                raise ValueError(f"HY4_AB_FILE {path}: {key}={value!r} is not an A/B switch")
            values[key] = value
    SWITCHES.clear()
    SWITCHES.update(values)
    return dict(SWITCHES)
