# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Hy4 vision tower, preprocessing, token expansion, 3D M-RoPE, and multimodal serving."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "deploy" / "hy4"))

torch = pytest.importorskip("torch")
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

CPU = torch.device("cpu")
OFFICIAL_PACKAGE = Path("/opt/models/Hy4-official-nvfp4-w4a16-gptq-q4")
OFFICIAL_MSE_PACKAGE = Path("/opt/models/Hy4-official-nvfp4-w4a16-mse")


def _png_data_uri(width: int, height: int, color=(200, 60, 40)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _tiny_vision_config(hidden: int = 32, inter: int = 64, out_hidden: int = 32, layers: int = 2) -> dict:
    return {
        "hidden_size": hidden,
        "intermediate_size": inter,
        "out_hidden_size": out_hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": 8,
        "num_channels": 3,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "max_image_size": 32,
        "rms_norm_eps": 1e-5,
        "hidden_act": "gelu",
        "interpolate_mode": "bilinear",
        "projector_type": "rmsnorm_mlp_adapter",
        "perceive_pre_norm": True,
        "perceive_post_norm": False,
        "use_image_newline_token": True,
        "cat_extra_token": 0,
    }


def _tiny_vl_config(*, index_topk: int = 32) -> dict:
    from test_hy4_dfly2 import _tiny_official_config

    cfg = _tiny_official_config()
    cfg["index_topk"] = index_topk
    cfg["text_config"]["index_topk"] = index_topk
    cfg["dfly_target_index_topk"] = index_topk
    cfg["text_config"]["dfly_target_index_topk"] = index_topk
    hidden = int(cfg["hidden_size"])
    cfg["vision_config"] = _tiny_vision_config(hidden=32, inter=64, out_hidden=hidden, layers=2)
    cfg["image_start_token_id"] = 80
    cfg["image_end_token_id"] = 81
    cfg["image_token_id"] = 82
    cfg["text_config"]["image_start_token_id"] = 80
    cfg["text_config"]["image_end_token_id"] = 81
    cfg["text_config"]["image_token_id"] = 82
    # Match tiny qk_rope_head_dim -> rope_dim // 2
    half = int(cfg["qk_rope_head_dim"]) // 2
    third = half // 3
    rope = {
        "mrope_interleaved": True,
        "mrope_section": [half - 2 * third, third, third],
        "rope_theta": 10000.0,
        "rope_type": "default",
    }
    cfg["rope_parameters"] = rope
    cfg["text_config"]["rope_parameters"] = dict(rope)
    return cfg


def _write_tiny_vl_snapshot(tmp_path: Path, cfg: dict, *, seed: int = 17) -> Path:
    from safetensors.torch import save_file

    from ignition.recipes.hy4.config import ModelConfig
    from ignition.recipes.hy4.weights import checkpoint_names

    (tmp_path / "config.json").write_text(json.dumps(cfg))
    model_cfg = ModelConfig.from_dict(cfg, pinned=False)
    gen = torch.Generator().manual_seed(seed)

    def rand(shape, dtype=torch.bfloat16, scale=0.05):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    def ones(shape, dtype=torch.bfloat16):
        return torch.ones(shape, dtype=dtype)

    c = model_cfg.text
    vc = c["vision_config"]
    h = model_cfg.hidden
    inter = c["intermediate_size"]
    vocab = model_cfg.vocabulary
    q_lora = c["q_lora_rank"]
    kv_lora = c["kv_lora_rank"]
    heads = model_cfg.heads
    qk_nope = c["qk_nope_head_dim"]
    qk_rope = c["qk_rope_head_dim"]
    v_dim = c["v_head_dim"]
    idx_h = c["index_n_heads"]
    idx_d = c["index_head_dim"]
    n_exp = model_cfg.experts
    moe_inter = c["moe_intermediate_size"]
    hc = c["hc_mult"]

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": rand((vocab, h)),
        "model.norm.weight": torch.ones((h,)),
        "lm_head.weight": rand((vocab, h)),
        "model.hc_head.hc_head_fn": rand((hc, hc * h)),
        "model.hc_head.hc_head_base": rand((hc,)),
        "model.hc_head.hc_head_scale": torch.ones((1,)),
    }
    for layer in range(model_cfg.layers):
        p = f"model.layers.{layer}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((h,))
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones((h,))
        for hc_name in ("hc_attn_layer", "hc_mlp_layer"):
            tensors[f"{p}.{hc_name}.hc_pre.hc_fn"] = rand((2 * hc, hc * h))
            tensors[f"{p}.{hc_name}.hc_pre.hc_base"] = rand((2 * hc,))
            tensors[f"{p}.{hc_name}.hc_pre.hc_scale"] = torch.ones((2,))
        a = f"{p}.self_attn"
        tensors[f"{a}.q_a_proj.weight"] = rand((q_lora, h))
        tensors[f"{a}.q_a_layernorm.weight"] = torch.ones((q_lora,))
        tensors[f"{a}.q_b_proj.weight"] = rand((heads * (qk_nope + qk_rope), q_lora))
        tensors[f"{a}.kv_a_proj_with_mqa.weight"] = rand((kv_lora + qk_rope, h))
        tensors[f"{a}.kv_a_layernorm.weight"] = torch.ones((kv_lora,))
        tensors[f"{a}.kv_b_proj.weight"] = rand((heads * (qk_nope + v_dim), kv_lora))
        tensors[f"{a}.o_proj.weight"] = rand((h, heads * v_dim))
        tensors[f"{a}.linear_gate.weight"] = rand((heads * v_dim, h))
        tensors[f"{a}.learnable_sink_param"] = rand((heads,), scale=0.1)
        if model_cfg.indexer_type(layer) == "full":
            tensors[f"{a}.indexer.wq_b.weight"] = rand((idx_h * idx_d, q_lora))
            tensors[f"{a}.indexer.wk.weight"] = rand((idx_d, h))
            tensors[f"{a}.indexer.k_norm.weight"] = torch.ones((idx_d,))
            tensors[f"{a}.indexer.k_norm.bias"] = torch.zeros((idx_d,))
            tensors[f"{a}.indexer.weights_proj.weight"] = rand((idx_h, h))
        if layer == 0:
            tensors[f"{p}.mlp.gate_proj.weight"] = rand((inter, h))
            tensors[f"{p}.mlp.up_proj.weight"] = rand((inter, h))
            tensors[f"{p}.mlp.down_proj.weight"] = rand((h, inter))
        else:
            tensors[f"{p}.mlp.gate.weight"] = rand((n_exp, h))
            tensors[f"{p}.mlp.gate.e_score_correction_bias"] = torch.zeros((n_exp,))
            tensors[f"{p}.mlp.shared_experts.gate_proj.weight"] = rand((moe_inter, h))
            tensors[f"{p}.mlp.shared_experts.up_proj.weight"] = rand((moe_inter, h))
            tensors[f"{p}.mlp.shared_experts.down_proj.weight"] = rand((h, moe_inter))
            tensors[f"{p}.mlp.experts.gate_up_proj"] = rand((n_exp, 2 * moe_inter, h))
            tensors[f"{p}.mlp.experts.down_proj"] = rand((n_exp, h, moe_inter))

    # DFly2 weights
    d_inter = model_cfg.dfly_intermediate_size
    hc_inter = model_cfg.dfly_hidden_correction_intermediate_size
    tensors["model.dfly_layers.final_norm.weight"] = torch.ones((h,))
    tensors["model.dfly_layers.mtp_fusion.eh_proj.weight"] = rand((h, 2 * h))
    tensors["model.dfly_layers.mtp_fusion.enorm.weight"] = torch.ones((h,))
    tensors["model.dfly_layers.mtp_fusion.hnorm.weight"] = torch.ones((h,))
    tensors["model.dfly_layers.mtp_fusion.gate"] = rand((h,), scale=0.1)
    tensors["model.dfly_layers.hidden_correction.embed_norm.weight"] = torch.ones((h,))
    tensors["model.dfly_layers.hidden_correction.hidden_norm.weight"] = torch.ones((h,))
    tensors["model.dfly_layers.hidden_correction.gate_proj.weight"] = rand((hc_inter, 2 * h))
    tensors["model.dfly_layers.hidden_correction.up_proj.weight"] = rand((hc_inter, 2 * h))
    tensors["model.dfly_layers.hidden_correction.down_proj.weight"] = rand((h, hc_inter))
    for dl in range(model_cfg.dfly_layers):
        dp = f"model.dfly_layers.{dl}"
        tensors[f"{dp}.input_layernorm.weight"] = torch.ones((h,))
        tensors[f"{dp}.post_attention_layernorm.weight"] = torch.ones((h,))
        da = f"{dp}.self_attn"
        tensors[f"{da}.q_a_proj.weight"] = rand((q_lora, h))
        tensors[f"{da}.q_a_layernorm.weight"] = torch.ones((q_lora,))
        tensors[f"{da}.q_b_proj.weight"] = rand((heads * (qk_nope + qk_rope), q_lora))
        tensors[f"{da}.kv_a_proj_with_mqa.weight"] = rand((kv_lora + qk_rope, h))
        tensors[f"{da}.kv_a_layernorm.weight"] = torch.ones((kv_lora,))
        tensors[f"{da}.kv_b_proj.weight"] = rand((heads * (qk_nope + v_dim), kv_lora))
        tensors[f"{da}.o_proj.weight"] = rand((h, heads * v_dim))
        tensors[f"{da}.linear_gate.weight"] = rand((heads * v_dim, h))
        tensors[f"{da}.learnable_sink_param"] = rand((heads,), scale=0.1)
        tensors[f"{dp}.mlp.gate_proj.weight"] = rand((d_inter, h))
        tensors[f"{dp}.mlp.up_proj.weight"] = rand((d_inter, h))
        tensors[f"{dp}.mlp.down_proj.weight"] = rand((h, d_inter))

    # Vision tower weights
    vh = int(vc["hidden_size"])
    vi = int(vc["intermediate_size"])
    vo = int(vc["out_hidden_size"])
    vp = int(vc["patch_size"])
    vm = int(vc["spatial_merge_size"])
    ve = int(vc["max_image_size"]) // vp
    p_inter = vh * vm * vm
    tensors[f"vit.embeddings.patch_embedding.weight"] = rand((vh, 3, vp, vp))
    tensors[f"vit.embeddings.patch_embedding.bias"] = rand((vh,))
    tensors[f"vit.embeddings.position_embedding.weight"] = rand((ve * ve + 1, vh))
    for vl in range(int(vc["num_hidden_layers"])):
        lp = f"vit.layers.{vl}"
        tensors[f"{lp}.input_layernorm.weight"] = ones((vh,))
        tensors[f"{lp}.input_layernorm.bias"] = rand((vh,))
        tensors[f"{lp}.post_attention_layernorm.weight"] = ones((vh,))
        tensors[f"{lp}.post_attention_layernorm.bias"] = rand((vh,))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"{lp}.self_attn.{proj}.weight"] = rand((vh, vh))
            tensors[f"{lp}.self_attn.{proj}.bias"] = rand((vh,))
        tensors[f"{lp}.mlp.dense_h_to_4h.weight"] = rand((vi, vh))
        tensors[f"{lp}.mlp.dense_h_to_4h.bias"] = rand((vi,))
        tensors[f"{lp}.mlp.dense_4h_to_h.weight"] = rand((vh, vi))
        tensors[f"{lp}.mlp.dense_4h_to_h.bias"] = rand((vh,))
    tensors["vit.perceive.norm.weight"] = ones((vh,))
    tensors["vit.perceive.proj.0.weight"] = rand((p_inter, vh, vm, vm))
    tensors["vit.perceive.proj.0.bias"] = rand((p_inter,))
    tensors["vit.perceive.proj.2.weight"] = rand((vo, p_inter, 1, 1))
    tensors["vit.perceive.proj.2.bias"] = rand((vo,))
    tensors["vit.perceive.image_newline"] = rand((vo,))

    expected = checkpoint_names(model_cfg, mtp=True, dfly=True, vision=True)
    assert set(tensors) == set(expected)

    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard))
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {"metadata": {"total_size": total_size}, "weight_map": {k: shard for k in tensors}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return tmp_path


# ---------------------------------------------------------------------------
# 1. smart_resize and water-filling auto-downscale
# ---------------------------------------------------------------------------
def test_smart_resize_and_water_filling_budget():
    from ignition.recipes.hy4.vision import (
        DEFAULT_MAX_PIXELS,
        DEFAULT_REQUEST_MAX_PIXELS,
        allocate_image_target_sizes,
        smart_resize,
    )

    assert smart_resize(2048, 2048) == (2048, 2048)
    assert smart_resize(32, 32) == (64, 64)  # raised to min_pixels=4096
    h4k, w4k = smart_resize(2160, 3840)
    assert h4k % 32 == 0 and w4k % 32 == 0 and h4k * w4k <= DEFAULT_MAX_PIXELS
    assert abs((w4k / h4k) - (3840 / 2160)) < 0.05

    with pytest.raises(ValueError, match="aspect ratio"):
        smart_resize(10, 5000)

    # 8 full 2048x2048 images keep full native resolution (zero downscale).
    eight = allocate_image_target_sizes([(2048, 2048)] * 8)
    assert eight == [(2048, 2048)] * 8
    assert sum(h * w for h, w in eight) == DEFAULT_REQUEST_MAX_PIXELS

    # 16 large images downscale smoothly and stay within request_max_pixels.
    sixteen = allocate_image_target_sizes([(2048, 2048)] * 16)
    assert len(sixteen) == 16
    assert all(h % 32 == 0 and w % 32 == 0 for h, w in sixteen)
    assert sum(h * w for h, w in sixteen) <= DEFAULT_REQUEST_MAX_PIXELS
    assert min(h * w for h, w in sixteen) >= 1_900_000  # ~2MP each at 16 concurrent images!

    # Water-filling preserves small images untouched while trimming large ones.
    mixed = [(256, 256), (256, 256)] + [(2048, 2048)] * 10
    mixed_targets = allocate_image_target_sizes(mixed)
    assert mixed_targets[0] == (256, 256)
    assert mixed_targets[1] == (256, 256)
    assert sum(h * w for h, w in mixed_targets) <= DEFAULT_REQUEST_MAX_PIXELS
    assert all(h * w > 3_000_000 for h, w in mixed_targets[2:])

    # detail="low" caps at 512x512 even when budget has headroom.
    low = allocate_image_target_sizes([(2048, 2048), (2048, 2048)], details=["low", "high"])
    assert low[0] == (512, 512)
    assert low[1] == (2048, 2048)


def test_preprocess_pack_unpack_and_pixel_values():
    from ignition.recipes.hy4.vision import (
        pack_u8_images,
        preprocess_pil_images,
        u8_to_pixel_values,
        unpack_u8_images,
    )

    imgs = [Image.new("RGB", (96, 64), (255, 128, 0)), Image.new("RGB", (64, 128), (0, 64, 255))]
    u8_list, grids = preprocess_pil_images(imgs)
    assert grids == [(1, 4, 6), (1, 8, 4)]
    packed = pack_u8_images(u8_list)
    unpacked = unpack_u8_images(packed, grids)
    for a, b in zip(u8_list, unpacked):
        assert torch.equal(a, b)

    pixels = u8_to_pixel_values(unpacked, dtype=torch.float32)
    assert pixels.shape == (4 * 6 + 8 * 4, 3 * 16 * 16)
    # Channel 0 of image 0 is 255 -> (255/255 - 0.5)/0.5 == +1.0
    first_patch = pixels[0].view(3, 16, 16)
    assert torch.allclose(first_patch[0], torch.ones((16, 16)))
    assert torch.allclose(first_patch[2], -torch.ones((16, 16)))


# ---------------------------------------------------------------------------
# 2. Token expansion and 3D M-RoPE positions
# ---------------------------------------------------------------------------
def test_expand_image_tokens_and_mrope_positions():
    from ignition.recipes.hy4.vision import compute_mrope_positions, expand_image_tokens

    cfg = {
        "image_start_token_id": 120118,
        "image_end_token_id": 120119,
        "image_token_id": 120120,
        "vision_config": {"spatial_merge_size": 2, "use_image_newline_token": True, "cat_extra_token": 0},
    }
    # Image 0: (1, 4, 6) -> merged (2, 4) = 8 tokens; Image 1: (1, 6, 4) -> merged (3, 3) = 9 tokens
    grids = [(1, 4, 6), (1, 6, 4)]
    raw_ids = [10, 11, 120118, 120120, 120119, 12, 120118, 120120, 120119, 13, 14]
    expanded = expand_image_tokens(raw_ids, grids, cfg)
    assert expanded == [10, 11, 120118, *[120120] * 8, 120119, 12, 120118, *[120120] * 9, 120119, 13, 14]

    pos, delta = compute_mrope_positions(expanded, grids, cfg)
    assert pos.shape == (3, len(expanded))
    # Prefix [10, 11, im_start]: indices 0, 1, 2
    assert pos[:, :3].tolist() == [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
    # Image 0 (rows=2, cols=4) starting at start_index=3
    assert pos[0, 3:11].tolist() == [3] * 8
    assert pos[1, 3:11].tolist() == [3, 3, 3, 3, 4, 4, 4, 4]
    assert pos[2, 3:11].tolist() == [3, 4, 5, 6, 3, 4, 5, 6]
    # Next start_index = 3 + max(2, 4) = 7 -> [im_end, 12, im_start] = 7, 8, 9
    assert pos[:, 11:14].tolist() == [[7, 8, 9], [7, 8, 9], [7, 8, 9]]
    # Image 1 (rows=3, cols=3) starting at start_index=10 -> next = 13
    assert pos[0, 14:23].tolist() == [10] * 9
    assert pos[1, 14:23].tolist() == [10, 10, 10, 11, 11, 11, 12, 12, 12]
    assert pos[2, 14:23].tolist() == [10, 11, 12, 10, 11, 12, 10, 11, 12]
    # Suffix [im_end, 13, 14] -> 13, 14, 15
    assert pos[:, 23:].tolist() == [[13, 14, 15], [13, 14, 15], [13, 14, 15]]
    assert delta == 15 + 1 - len(expanded) == 16 - 26 == -10

    with pytest.raises(ValueError, match="malformed"):
        expand_image_tokens([120118, 99, 120119], [(1, 4, 4)], cfg)
    with pytest.raises(ValueError, match="without image inputs"):
        expand_image_tokens([120118, 120120, 120119], [], cfg)


# ---------------------------------------------------------------------------
# 3. 3D interleaved M-RoPE vs 1D RoPE and CUDA Triton kernel parity
# ---------------------------------------------------------------------------
def test_interleaved_mrope_cpu_and_cuda():
    from ignition.recipes.hy4.attention import apply_interleaved_rope

    gen = torch.Generator().manual_seed(42)
    x = torch.randn((7, 4, 96), generator=gen, dtype=torch.bfloat16)
    pos_1d = torch.tensor([0, 1, 2, 5, 8, 13, 21], dtype=torch.long)
    pos_3d_same = pos_1d.repeat(3, 1)

    y_1d = apply_interleaved_rope(x, pos_1d, rope_dim=64, theta=10_000_000.0)
    y_3d_same = apply_interleaved_rope(x, pos_3d_same, rope_dim=64, theta=10_000_000.0, mrope_section=(12, 10, 10))
    assert torch.equal(y_1d, y_3d_same)

    # Distinct T, H, W coordinates match explicit pair-by-pair axis routing.
    pos_3d = torch.tensor([
        [0, 3, 3, 3, 3, 7, 8],
        [0, 3, 3, 4, 4, 7, 8],
        [0, 3, 4, 3, 4, 7, 8],
    ], dtype=torch.long)
    y_3d = apply_interleaved_rope(x.float(), pos_3d, rope_dim=64, theta=10_000_000.0, mrope_section=(12, 10, 10))
    # Verify non-rope prefix untouched and each rotary pair uses its assigned axis.
    assert torch.equal(y_3d[..., :32], x.float()[..., :32])
    y_t = apply_interleaved_rope(x.float(), pos_3d[0], rope_dim=64, theta=10_000_000.0)
    y_h = apply_interleaved_rope(x.float(), pos_3d[1], rope_dim=64, theta=10_000_000.0)
    y_w = apply_interleaved_rope(x.float(), pos_3d[2], rope_dim=64, theta=10_000_000.0)
    for pair in range(32):
        lo, hi = 32 + 2 * pair, 32 + 2 * pair + 2
        ref = y_h if (pair < 30 and pair % 3 == 1) else (y_w if (pair < 30 and pair % 3 == 2) else y_t)
        assert torch.allclose(y_3d[..., lo:hi], ref[..., lo:hi], atol=1e-6, rtol=1e-6)

    if torch.cuda.is_available():
        from ignition.recipes.hy4.fused_ops import mrope_interleaved, rope_interleaved

        dev = torch.device("cuda")
        xc = x.to(dev)
        p1c, p3sc, p3c = pos_1d.to(dev), pos_3d_same.to(dev), pos_3d.to(dev)
        assert torch.equal(
            rope_interleaved(xc, p1c, rope_dim=64, theta=10_000_000.0),
            mrope_interleaved(xc, p3sc, rope_dim=64, theta=10_000_000.0, mrope_section=(12, 10, 10)),
        )
        mc = mrope_interleaved(xc.float(), p3c, rope_dim=64, theta=10_000_000.0, mrope_section=(12, 10, 10))
        assert torch.allclose(mc.cpu(), y_3d, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. TP1 vs TP2/TP8 VisionTower parity and Decoder M-RoPE + rope_delta parity
# ---------------------------------------------------------------------------
def test_vision_tower_tp_parity_and_decoder_mrope_end_to_end(tmp_path):
    from ignition.recipes.hy4.bootstrap import PreparationConfig, construct_rank
    from ignition.recipes.hy4.collectives import SimulatedGroup
    from ignition.recipes.hy4.vision import (
        compute_mrope_positions,
        expand_image_tokens,
        preprocess_pil_images,
    )

    cfg = _tiny_vl_config()
    snap = _write_tiny_vl_snapshot(tmp_path, cfg)

    prep1 = PreparationConfig(devices=(0,), mtp=True, prefill_chunk_size=64)
    r1 = construct_rank(snap, prep1, rank=0, device=CPU, pinned=False, mtp=True, vision=True,
                        cache_rows=2, cache_capacity=64, world_size=1)

    # Multi-image VisionTower parity: TP1 vs TP2 and TP4 (verifies bias counted once + microbatching).
    imgs = [Image.new("RGB", (16, 24), (180, 40, 210)), Image.new("RGB", (24, 16), (30, 220, 90))]
    u8_list, grids = preprocess_pil_images(imgs, patch_size=4, merge_size=2, min_pixels=64, max_pixels=1024)
    emb_tp1 = r1.weights.vision.encode_u8_images(u8_list, grids)
    emb_tp1_micro = r1.weights.vision.encode_u8_images(u8_list, grids, max_patches_per_batch=1)
    assert torch.allclose(emb_tp1.float(), emb_tp1_micro.float(), atol=2e-2, rtol=2e-2)

    for world in (2, 4):
        group = SimulatedGroup(world)

        def run_vit(rank):
            def body(coll):
                prep = PreparationConfig(devices=tuple(range(8)), mtp=True, prefill_chunk_size=64)
                built = construct_rank(snap, prep, rank=rank, device=CPU, pinned=False, mtp=True,
                                       vision=True, cache_rows=2, cache_capacity=64,
                                       world_size=world, collectives=coll)
                return built.weights.vision.encode_u8_images(u8_list, grids, collectives=coll)

            return body

        outs = group.run([run_vit(rank) for rank in range(world)])
        for rank_out in outs:
            assert torch.allclose(rank_out.float(), emb_tp1.float(), atol=5e-2, rtol=5e-2)

    # End-to-end multimodal decoder prefill (full vs chunked) + decode with rope_delta + DFly2.
    raw_ids = [1, 2, 80, 82, 81, 3, 80, 82, 81, 4, 5]
    expanded = expand_image_tokens(raw_ids, grids, cfg)
    mrope_pos, rope_delta = compute_mrope_positions(expanded, grids, cfg)
    assert rope_delta < 0
    im_idx = torch.tensor([i for i, t in enumerate(expanded) if t == 82], dtype=torch.long)
    assert int(im_idx.numel()) == int(emb_tp1.shape[0])

    # Reference: single forward over the entire prompt + decode step + DFly2 draft with rope_delta.
    dec1 = r1.decoder
    full_t = torch.tensor([expanded], dtype=torch.long)
    logits_full, hidden_full, _ = dec1.forward(
        full_t, request_rows=[0], return_hidden=True,
        rope_positions=mrope_pos, mm_embeds=(im_idx, emb_tp1),
    )
    dec1.complete([0], full_t)
    dec1.set_rope_delta(0, rope_delta)
    gen_tok = torch.tensor([[7]], dtype=torch.long)
    logits_dec_delta = dec1.decode_step(gen_tok, request_rows=[0])
    dec1.complete([0], gen_tok)
    dfly_draft_delta, _ = dec1.dfly_draft(
        torch.tensor([9]), hidden_full[0, -1:], request_rows=[0], k=2
    )

    # Chunked prefill splitting RIGHT THROUGH image 0 + decode with rope_delta on row 1.
    split = 10
    dec1.release([1])
    dec1.set_rope_delta(1, rope_delta)
    t_a, t_b = full_t[:, :split], full_t[:, split:]
    m_a = im_idx < split
    m_b = ~m_a
    dec1.forward(
        t_a, request_rows=[1], logits_rows="none",
        rope_positions=mrope_pos[:, :split], mm_embeds=(im_idx[m_a], emb_tp1[m_a]),
    )
    dec1.complete([1], t_a)
    logits_b, hidden_b, _ = dec1.forward(
        t_b, request_rows=[1], return_hidden=True,
        rope_positions=mrope_pos[:, split:], mm_embeds=(im_idx[m_b] - split, emb_tp1[m_b]),
    )
    dec1.complete([1], t_b)
    assert torch.allclose(logits_b, logits_full[:, split:], atol=2e-2, rtol=2e-2)

    logits_dec_row1 = dec1.decode_step(gen_tok, request_rows=[1])
    dec1.complete([1], gen_tok)
    assert torch.allclose(logits_dec_row1, logits_dec_delta, atol=2e-2, rtol=2e-2)

    dfly_draft_row1, _ = dec1.dfly_draft(
        torch.tensor([9]), hidden_b[0, -1:], request_rows=[1], k=2
    )
    assert torch.equal(dfly_draft_row1, dfly_draft_delta)

    # Verify release resets rope_delta cleanly.
    dec1.release([1])
    assert dec1.rope_delta_of(1) == 0
    assert int(dec1._rope_deltas_dev[1]) == 0

    # Verify 2-rank CP SimulatedGroup multimodal prefill + decode matches TP1!
    group2 = SimulatedGroup(2)

    def run_cp2(rank):
        def body(coll):
            prep = PreparationConfig(devices=tuple(range(8)), mtp=True, prefill_chunk_size=64)
            built = construct_rank(snap, prep, rank=rank, device=CPU, pinned=False, mtp=True,
                                   vision=True, cache_rows=2, cache_capacity=64,
                                   world_size=2, collectives=coll)
            dec = built.decoder
            emb = built.weights.vision.encode_u8_images(u8_list, grids, collectives=coll)
            dec.set_rope_delta(0, rope_delta)
            l_pre = dec.forward(full_t, request_rows=[0], rope_positions=mrope_pos,
                                mm_embeds=(im_idx, emb))
            dec.complete([0], full_t)
            l_dec = dec.decode_step(gen_tok, request_rows=[0])
            return l_pre, l_dec

        return body

    cp_outs = group2.run([run_cp2(0), run_cp2(1)])
    assert torch.nn.functional.cosine_similarity(
        cp_outs[0][0].reshape(1, -1), logits_full.reshape(1, -1)
    ).item() > 0.999
    assert (cp_outs[0][0] - logits_full).abs().mean().item() < 0.015
    assert torch.allclose(cp_outs[0][1], logits_dec_delta, atol=5e-2, rtol=5e-2)
    assert torch.equal(cp_outs[0][0], cp_outs[1][0])
    assert torch.equal(cp_outs[0][1], cp_outs[1][1])

    # Also exercise sparse selection (seq_len > index_topk=12) under 2-rank CP with 3D M-RoPE
    # and block-split local_candidates (verifying 2D mrope_positions slicing in attention.py).
    cfg_sparse = _tiny_vl_config(index_topk=12)
    (tmp_path / "sparse").mkdir(exist_ok=True)
    snap_sparse = _write_tiny_vl_snapshot(tmp_path / "sparse", cfg_sparse)

    def run_cp2_sparse(rank):
        def body(coll):
            prep = PreparationConfig(devices=tuple(range(8)), mtp=True, prefill_chunk_size=64)
            built = construct_rank(snap_sparse, prep, rank=rank, device=CPU, pinned=False, mtp=True,
                                   vision=True, cache_rows=2, cache_capacity=64,
                                   world_size=2, collectives=coll)
            # Force block-splitting inside `local_candidates` to verify 2D `positions[:, start:start+block]`.
            for layer in built.weights.layers:
                layer.attention.INDEX_CANDIDATE_BLOCK_BYTES = 1
            dec = built.decoder
            emb = built.weights.vision.encode_u8_images(u8_list, grids, collectives=coll)
            dec.set_rope_delta(0, rope_delta)
            l_pre = dec.forward(full_t, request_rows=[0], rope_positions=mrope_pos,
                                mm_embeds=(im_idx, emb))
            dec.complete([0], full_t)
            l_dec = dec.decode_step(gen_tok, request_rows=[0])
            return l_pre, l_dec

        return body

    sp_outs = SimulatedGroup(2).run([run_cp2_sparse(0), run_cp2_sparse(1)])
    assert torch.isfinite(sp_outs[0][0]).all() and torch.isfinite(sp_outs[0][1]).all()
    assert torch.equal(sp_outs[0][0], sp_outs[1][0])
    assert torch.equal(sp_outs[0][1], sp_outs[1][1])


# ---------------------------------------------------------------------------
# 5. Real checkpoint headers dry-run with vision=True at TP8
# ---------------------------------------------------------------------------
def test_real_package_vision_headers_dry_run():
    from ignition.recipes.hy4.bootstrap import PreparationConfig, construct_rank
    from ignition.recipes.hy4.collectives import SimulatedGroup

    pkg = OFFICIAL_PACKAGE if (OFFICIAL_PACKAGE / "config.json").is_file() else OFFICIAL_MSE_PACKAGE
    if not (pkg / "config.json").is_file():
        pytest.skip("official Hy4 packed package not present on this host")

    for rank in (0, 7):
        built = construct_rank(
            str(pkg),
            PreparationConfig(devices=tuple(range(8)), mtp=True, prefill_chunk_size=1024),
            rank=rank, device=CPU, pinned=True, mtp=True, vision=True,
            cache_rows=1, cache_capacity=128, headers_only=True, world_size=8,
            collectives=SimulatedGroup(8).collectives(rank),
        )
        assert built.weights.vision is not None
        assert built.memory_report["vision"] is True
        # 2,287 text + 80 active DFly2 + 649 vit = 3,016 loaded tensors.
        assert len(built.weights.used_names) == 2287 + 80 + 649
        # Verify TP8 sharding of ViT heads (16/8=2), MLP inter (6144/8=768), perceive (6144/8=768).
        layer0 = built.weights.vision.layers[0]
        assert layer0.heads_local == 2 and layer0.head_dim == 96
        assert tuple(layer0.qkv_weight.shape) == (3 * 192, 1536)
        assert tuple(layer0.fc1_weight.shape) == (768, 1536)
        assert tuple(built.weights.vision.perceive.proj0_weight.shape) == (768, 1536, 2, 2)


# ---------------------------------------------------------------------------
# 6. h4_serve.py multimodal message parsing & validation
# ---------------------------------------------------------------------------
def test_h4_serve_multimodal_message_extraction():
    import h4_serve

    uri = _png_data_uri(128, 96)
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these images:"},
                {"type": "image_url", "image_url": {"url": uri, "detail": "high"}},
                {"type": "input_image", "image_url": uri, "detail": "low"},
                {"type": "image", "image": uri},
            ],
        },
    ]
    norm, u8_list, grids = h4_serve.extract_and_prepare_multimodal_messages(
        msgs, vision_enabled=True, max_images=8,
    )
    assert len(u8_list) == 3 and len(grids) == 3
    assert [p["type"] for p in norm[1]["content"]] == ["text", "image", "image", "image"]

    # Pure text passes through unchanged.
    text_msgs = [{"role": "user", "content": "hello"}]
    norm_t, u8_t, grids_t = h4_serve.extract_and_prepare_multimodal_messages(
        text_msgs, vision_enabled=True,
    )
    assert norm_t is text_msgs and u8_t == [] and grids_t == []

    # Rejects images when vision is disabled.
    with pytest.raises(ValueError, match="not enabled"):
        h4_serve.extract_and_prepare_multimodal_messages(msgs, vision_enabled=False)

    # Rejects images in system role.
    sys_img = [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]
    with pytest.raises(ValueError, match="system"):
        h4_serve.extract_and_prepare_multimodal_messages(sys_img, vision_enabled=True)

    # Rejects videos.
    vid = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}]}]
    with pytest.raises(ValueError, match="video"):
        h4_serve.extract_and_prepare_multimodal_messages(vid, vision_enabled=True)

    # Rejects local file paths (security) and bad base64.
    bad_file = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}]
    with pytest.raises(ValueError, match="data URI"):
        h4_serve.extract_and_prepare_multimodal_messages(bad_file, vision_enabled=True)

    bad_b64 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!notb64!!!"}}]}]
    with pytest.raises(ValueError, match="base64"):
        h4_serve.extract_and_prepare_multimodal_messages(bad_b64, vision_enabled=True)

    # Rejects exceeding max_images.
    too_many = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}] * 5}]
    with pytest.raises(ValueError, match="at most 4 images"):
        h4_serve.extract_and_prepare_multimodal_messages(too_many, vision_enabled=True, max_images=4)
