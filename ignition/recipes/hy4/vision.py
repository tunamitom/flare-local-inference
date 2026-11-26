# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Hy4 vision tower, image preprocessing, token expansion, and 3D M-RoPE geometry.

Implements the official `tencent/Hy4` (`hy_v4_vl`) vision pipeline:

1. **Image preprocessing (`smart_resize`, `preprocess_pil_images`, `u8_to_pixel_values`):**
   Matches `HYV4VLImageProcessor` (`patch_size=16`, `merge_size=2`, factor 32,
   `min_pixels=4096`, `max_pixels=4194304`, antialiased bicubic resize via
   `torchvision.transforms.v2.functional.resize`, mean/std `[0.5, 0.5, 0.5]`).
   For multi-image requests exceeding the per-request pixel budget (default
   `33,554,432` = eight full `2048x2048` images), water-filling auto-downscale
   preserves smaller images at native resolution and scales large images down
   smoothly with aspect ratio and 32-pixel alignment preserved.
2. **Token expansion and 3D M-RoPE (`expand_image_tokens`, `compute_mrope_positions`):**
   Replaces each `[image_start, image_token, image_end]` triplet with the image's
   `(h // 2) * (w // 2 + 1)` placeholder tokens and builds `(3, seq_len)` T/H/W
   M-RoPE coordinates plus the scalar `rope_delta = max_pos + 1 - seq_len` used
   by all subsequent 1-D decode, verification, and DFly2 steps.
3. **Tensor-parallel ViT + perceive adapter (`Hy4VisionTower`):**
   Shards all 40 BF16 ViT blocks (16 heads -> `16 // world` heads/rank,
   intermediate 6144 -> `6144 // world`) and the 2x2 spatial-merge `vit.perceive`
   adapter across the TP group (~339 MiB/rank at TP8 instead of 2.30 GiB/rank).
   All-reduces pack `[N, 1536]` or `[N, 6144]` partials into prepared
   `[rows, 6144]` chunks over the existing `PcieDcpCollectives` transport with
   zero additional IPC pool allocations, and processes images in bounded patch
   microbatches (`<= 16,384` patches) so peak transient activation memory stays
   below 200 MiB per rank.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .attention import rms_norm

MAX_ASPECT_RATIO = 200
DEFAULT_PATCH_SIZE = 16
DEFAULT_MERGE_SIZE = 2
DEFAULT_MIN_PIXELS = 4096
DEFAULT_MAX_PIXELS = 4_194_304          # 2048 x 2048 (official img_max_token_num=4096)
DEFAULT_LOW_DETAIL_MAX_PIXELS = 262_144 # 512 x 512 for OpenAI detail="low"
DEFAULT_REQUEST_MAX_PIXELS = 33_554_432 # 8 x 2048 x 2048 at full quality
DEFAULT_MAX_IMAGES_PER_REQUEST = 32
DEFAULT_VIT_MICROBATCH_PATCHES = 16_384


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Compute `(h, w)` aligned to `factor` within `[min_pixels, max_pixels]`."""
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("Image dimensions and pixel limits must be positive and ordered")
    if max(height, width) / min(height, width) > MAX_ASPECT_RATIO:
        raise ValueError(f"Image aspect ratio must not exceed {MAX_ASPECT_RATIO}")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    if h * w > max_pixels:
        raise ValueError("Image aspect ratio and patch rounding exceed max_pixels")
    return int(h), int(w)


def allocate_image_target_sizes(
    image_sizes: list[tuple[int, int]],
    details: list[str | None] | None = None,
    *,
    factor: int = 32,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    low_detail_max_pixels: int = DEFAULT_LOW_DETAIL_MAX_PIXELS,
    request_max_pixels: int = DEFAULT_REQUEST_MAX_PIXELS,
) -> list[tuple[int, int]]:
    """Choose target `(height, width)` per image using water-filling auto-downscale.

    Up to `request_max_pixels` (default 8 full `2048x2048` images), every image
    keeps its full `smart_resize` resolution (capped at `low_detail_max_pixels`
    when `detail == "low"`). When a request exceeds `request_max_pixels`, small
    images keep their native pixels and larger images share the remaining pixel
    budget equally while preserving aspect ratios and `factor` alignment.
    """
    n = len(image_sizes)
    if n == 0:
        return []
    if details is None:
        details = [None] * n
    if len(details) != n:
        raise ValueError("image detail hints must match image count")
    if request_max_pixels < n * min_pixels:
        raise ValueError(
            f"request pixel budget {request_max_pixels} cannot fit {n} images "
            f"at min_pixels={min_pixels}"
        )

    caps = [
        min(max_pixels, low_detail_max_pixels) if d == "low" else max_pixels
        for d in details
    ]
    natural = [
        smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=cap)
        for (h, w), cap in zip(image_sizes, caps)
    ]
    desired = [h * w for h, w in natural]
    if sum(desired) <= request_max_pixels:
        return natural

    # Water-filling: lock images that fit within the equal share of remaining budget.
    order = sorted(range(n), key=lambda idx: desired[idx])
    per_budget = [0] * n
    remaining = int(request_max_pixels)
    for pos, idx in enumerate(order):
        left = n - pos
        share = remaining // left
        if desired[idx] <= share:
            per_budget[idx] = desired[idx]
            remaining -= desired[idx]
        else:
            equal = max(min_pixels, share)
            for tail_idx in order[pos:]:
                per_budget[tail_idx] = min(caps[tail_idx], equal)
            break

    targets = []
    for idx, ((h, w), budget) in enumerate(zip(image_sizes, per_budget)):
        if budget >= desired[idx]:
            targets.append(natural[idx])
        else:
            targets.append(
                smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=max(min_pixels, budget))
            )
    return targets


def resize_pil_to_u8(image, target_hw: tuple[int, int]) -> torch.Tensor:
    """Convert a PIL image to RGB and resize to `[3, H, W]` uint8 matching `HYV4VLImageProcessor`."""
    import numpy as np
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as tvf

    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()  # [3, H, W] uint8
    h, w = int(target_hw[0]), int(target_hw[1])
    if int(tensor.shape[1]) != h or int(tensor.shape[2]) != w:
        tensor = tvf.resize(
            tensor,
            [h, w],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    return tensor.contiguous()


def preprocess_pil_images(
    images: list,
    details: list[str | None] | None = None,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    merge_size: int = DEFAULT_MERGE_SIZE,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    low_detail_max_pixels: int = DEFAULT_LOW_DETAIL_MAX_PIXELS,
    request_max_pixels: int = DEFAULT_REQUEST_MAX_PIXELS,
) -> tuple[list[torch.Tensor], list[tuple[int, int, int]]]:
    """Resize PIL images to uint8 `[3, H, W]` tensors and `(1, H//patch, W//patch)` grids."""
    if not images:
        return [], []
    factor = int(patch_size) * int(merge_size)
    sizes = [(int(img.height), int(img.width)) for img in images]
    targets = allocate_image_target_sizes(
        sizes,
        details=details,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        low_detail_max_pixels=low_detail_max_pixels,
        request_max_pixels=request_max_pixels,
    )
    u8_list = []
    grids = []
    for img, (h, w) in zip(images, targets):
        u8_list.append(resize_pil_to_u8(img, (h, w)))
        grids.append((1, h // patch_size, w // patch_size))
    return u8_list, grids


def pack_u8_images(u8_list: list[torch.Tensor]) -> torch.Tensor:
    """Pack resized `[3, H, W]` uint8 images into one flat contiguous uint8 vector."""
    if not u8_list:
        return torch.empty((0,), dtype=torch.uint8)
    return torch.cat([t.contiguous().reshape(-1) for t in u8_list], dim=0).contiguous()


def unpack_u8_images(
    flat_u8: torch.Tensor,
    grids: list[tuple[int, int, int]],
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    channels: int = 3,
) -> list[torch.Tensor]:
    """Slice a packed uint8 buffer back into `[3, H, W]` tensors matching `grids`."""
    out = []
    offset = 0
    for t, h, w in grids:
        if int(t) != 1:
            raise ValueError(f"Hy4 image grid expects temporal extent 1, got {t}")
        px_h, px_w = int(h) * patch_size, int(w) * patch_size
        nbytes = channels * px_h * px_w
        out.append(flat_u8[offset:offset + nbytes].view(channels, px_h, px_w))
        offset += nbytes
    if offset != int(flat_u8.numel()):
        raise ValueError(f"packed image byte count {int(flat_u8.numel())} != expected {offset}")
    return out


def u8_to_pixel_values(
    u8_images: list[torch.Tensor],
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    rescale_factor: float = 1.0 / 255.0,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Rescale, normalize, and patchify `[3, H, W]` uint8 images into `[N_patches, 3*P*P]`."""
    parts = []
    dev = device if device is not None else u8_images[0].device
    mean_t = torch.tensor(mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    for img in u8_images:
        c, h, w = (int(v) for v in img.shape)
        if h % patch_size or w % patch_size:
            raise ValueError(f"Image dimensions {(h, w)} must divide by patch_size={patch_size}")
        x = img.to(device=dev, dtype=torch.float32).unsqueeze(0)
        x = (x * rescale_factor - mean_t) / std_t
        patches = (
            x.reshape(1, c, h // patch_size, patch_size, w // patch_size, patch_size)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, c * patch_size * patch_size)
        )
        parts.append(patches.to(dtype=dtype))
    return torch.cat(parts, dim=0)


def vision_token_grid(grid_thw: tuple[int, int, int] | list[int], vision_cfg: dict) -> tuple[int, int, int]:
    """Merged `(frames, rows, cols)` token grid for one image (`cols` includes newline column)."""
    t, h, w = (int(v) for v in grid_thw)
    if min(t, h, w) <= 0:
        raise ValueError(f"Vision grid dimensions must be positive, got {(t, h, w)}")
    if t != 1:
        raise ValueError(f"Hy4 image grid expects t=1, got {t}")
    merge = int(vision_cfg.get("spatial_merge_size", DEFAULT_MERGE_SIZE))
    if h % merge or w % merge:
        raise ValueError(f"Vision grid {(t, h, w)} must divide by spatial_merge_size={merge}")
    use_newline = bool(vision_cfg.get("use_image_newline_token", True))
    return 1, h // merge, w // merge + int(use_newline)


def vision_token_count(grid_thw: tuple[int, int, int] | list[int], vision_cfg: dict) -> int:
    """Number of `image_token_id` tokens emitted for one image grid."""
    frames, rows, cols = vision_token_grid(grid_thw, vision_cfg)
    extra = 2 * int(bool(vision_cfg.get("cat_extra_token", 0)))
    return frames * (rows * cols + extra)


def expand_image_tokens(
    token_ids: list[int],
    image_grids: list[tuple[int, int, int]],
    config,
) -> list[int]:
    """Expand each `[image_start, image_token, image_end]` triplet to its full token span."""
    cfg = config.text if hasattr(config, "text") else config
    vision_cfg = cfg["vision_config"]
    im_start = int(cfg["image_start_token_id"])
    im_tok = int(cfg["image_token_id"])
    im_end = int(cfg["image_end_token_id"])

    if not image_grids:
        if any(tok in (im_start, im_tok, im_end) for tok in token_ids):
            raise ValueError("Prompt contains image placeholder tokens without image inputs")
        return list(token_ids)

    out: list[int] = []
    img_idx = 0
    i = 0
    n = len(token_ids)
    while i < n:
        tok = int(token_ids[i])
        if tok == im_start:
            if i + 2 >= n or int(token_ids[i + 1]) != im_tok or int(token_ids[i + 2]) != im_end:
                raise ValueError("Prompt has a malformed or partially expanded image placeholder")
            if img_idx >= len(image_grids):
                raise ValueError("Prompt has more image placeholders than images")
            count = vision_token_count(image_grids[img_idx], vision_cfg)
            out.append(im_start)
            out.extend([im_tok] * count)
            out.append(im_end)
            img_idx += 1
            i += 3
        elif tok in (im_tok, im_end):
            raise ValueError("Prompt has an unpaired image placeholder token")
        else:
            out.append(tok)
            i += 1
    if img_idx != len(image_grids):
        raise ValueError(
            f"Prompt has {img_idx} image placeholder(s) for {len(image_grids)} image(s)"
        )
    return out


def compute_mrope_positions(
    input_ids: list[int],
    image_grids: list[tuple[int, int, int]],
    config,
) -> tuple[torch.Tensor, int]:
    """Compute `(mrope_positions [3, seq_len] int64, rope_delta int)` matching `get_hy_v4_vl_mrope_positions`."""
    n = len(input_ids)
    positions = torch.arange(n, dtype=torch.long).repeat(3, 1)
    if not n or not image_grids:
        return positions, 0
    cfg = config.text if hasattr(config, "text") else config
    vision_cfg = cfg["vision_config"]
    im_start = int(cfg["image_start_token_id"])
    im_tok = int(cfg["image_token_id"])
    im_end = int(cfg["image_end_token_id"])
    extra = int(bool(vision_cfg.get("cat_extra_token", 0)))

    tokens = torch.tensor(input_ids, dtype=torch.long)
    starts = torch.where(tokens == im_start)[0].tolist()
    ends = torch.where(tokens == im_end)[0].tolist()
    if len(starts) != len(ends) or len(starts) != len(image_grids):
        raise ValueError(
            f"Hy4 image boundaries ({len(starts)} starts, {len(ends)} ends) "
            f"must match {len(image_grids)} image(s)"
        )

    start_pos = 0
    start_index = 0
    covered = 0
    for img_idx, grid in enumerate(image_grids):
        begin = starts[img_idx] + 1 + extra
        if start_pos < begin:
            span = begin - start_pos
            positions[:, start_pos:begin] = torch.arange(span, dtype=torch.long) + start_index
            start_index += span
        _, rows, cols = vision_token_grid(grid, vision_cfg)
        count = rows * cols
        end = begin + count
        if end + extra != ends[img_idx] or not bool(
            torch.all(tokens[begin - extra:end + extra] == im_tok)
        ):
            raise ValueError("Hy4 image placeholder tokens do not match grid boundaries")
        covered += count + 2 * extra
        positions[0, begin:end] = start_index
        positions[1, begin:end] = torch.arange(rows, dtype=torch.long).repeat_interleave(cols) + start_index
        positions[2, begin:end] = torch.arange(cols, dtype=torch.long).repeat(rows) + start_index
        start_index += max(rows, cols)
        start_pos = begin + count

    if start_pos < n:
        positions[:, start_pos:] = torch.arange(n - start_pos, dtype=torch.long) + start_index
    if int((tokens == im_tok).sum()) != covered:
        raise ValueError("Hy4 image placeholder tokens lie outside image boundaries")
    delta = int(positions.max().item()) + 1 - n
    return positions, delta


def _vit_all_reduce(collectives, tensor: torch.Tensor) -> torch.Tensor:
    """TP sum for `[N, D]` BF16 vision tensors (`D` in `{1536, 6144}`) reusing `PcieDcpCollectives`."""
    if collectives is None or int(getattr(collectives, "world_size", 1)) == 1:
        return tensor
    transport = getattr(collectives, "transport", None)
    ar_plans = getattr(transport, "_ar_plans", None) if transport is not None else None
    if transport is None or not ar_plans:
        return collectives.all_reduce(tensor)

    reduce_width = int(transport.reduce_width)
    orig_shape = tuple(tensor.shape)
    flat = tensor.contiguous().reshape(-1)
    total = int(flat.numel())
    if total == 0:
        return tensor
    prepared_widths = sorted(int(w) for w in ar_plans.keys())
    max_w = prepared_widths[-1]
    rows_needed = (total + reduce_width - 1) // reduce_width
    out_flat = torch.empty((total,), dtype=tensor.dtype, device=tensor.device)
    elem_off = 0
    rows_left = rows_needed
    while rows_left > 0:
        if rows_left >= max_w:
            w = max_w
            chunk_elems = w * reduce_width
            piece = flat[elem_off:elem_off + chunk_elems]
            if int(piece.numel()) < chunk_elems:
                padded = flat.new_zeros((chunk_elems,))
                padded[:int(piece.numel())].copy_(piece)
                reduced = collectives.all_reduce(padded.view(w, reduce_width)).reshape(-1)
                out_flat[elem_off:elem_off + int(piece.numel())].copy_(reduced[:int(piece.numel())])
            else:
                reduced = collectives.all_reduce(piece.view(w, reduce_width)).reshape(-1)
                out_flat[elem_off:elem_off + chunk_elems].copy_(reduced)
            elem_off += min(chunk_elems, total - elem_off)
            rows_left -= w
        else:
            w = next((cand for cand in prepared_widths if cand >= rows_left), None)
            if w is None:
                raise RuntimeError(
                    f"no prepared all-reduce width >= {rows_left} in {prepared_widths}"
                )
            rem = total - elem_off
            if rem == w * reduce_width:
                reduced = collectives.all_reduce(flat[elem_off:].view(w, reduce_width)).reshape(-1)
                out_flat[elem_off:].copy_(reduced)
            else:
                padded = flat.new_zeros((w * reduce_width,))
                padded[:rem].copy_(flat[elem_off:])
                reduced = collectives.all_reduce(padded.view(w, reduce_width)).reshape(-1)
                out_flat[elem_off:].copy_(reduced[:rem])
            rows_left = 0
    return out_flat.view(orig_shape)


@dataclass(frozen=True)
class Hy4VisionPatchEmbed:
    """Patch Conv2d + bilinearly interpolated 2D learned position embeddings."""

    patch_weight: torch.Tensor     # [1536, 3, 16, 16] BF16
    patch_bias: torch.Tensor       # [1536] BF16
    pos_weight: torch.Tensor       # [16385, 1536] BF16
    patch_size: int
    num_channels: int
    position_edge: int
    interpolate_mode: str = "bilinear"

    def forward(self, pixel_values: torch.Tensor, grid_thw: list[tuple[int, int, int]]) -> torch.Tensor:
        hidden = int(self.patch_weight.shape[0])
        patches = pixel_values.to(device=self.patch_weight.device, dtype=self.patch_weight.dtype)
        patches = patches.reshape(-1, self.num_channels, self.patch_size, self.patch_size)
        patches = F.conv2d(
            patches,
            self.patch_weight,
            self.patch_bias,
            stride=self.patch_size,
        ).reshape(-1, hidden)

        pos_grid = (
            self.pos_weight[1:]
            .float()
            .reshape(1, self.position_edge, self.position_edge, hidden)
            .permute(0, 3, 1, 2)
        )
        positional = []
        for t, h, w in grid_thw:
            resized = F.interpolate(
                pos_grid,
                scale_factor=((int(h) + 0.1) / self.position_edge, (int(w) + 0.1) / self.position_edge),
                mode=self.interpolate_mode,
                align_corners=False,
            )
            pos_flat = resized.flatten(2).transpose(1, 2).reshape(-1, hidden).to(patches.dtype)
            if int(t) > 1:
                pos_flat = pos_flat.repeat(int(t), 1)
            positional.append(pos_flat)
        return patches + torch.cat(positional, dim=0)


@dataclass(frozen=True)
class Hy4VisionLayer:
    """One TP-sharded ViT encoder block (LayerNorm -> MHA -> LayerNorm -> GELU MLP)."""

    input_norm_w: torch.Tensor     # [1536]
    input_norm_b: torch.Tensor     # [1536]
    qkv_weight: torch.Tensor       # [3 * heads_local * head_dim, 1536]
    qkv_bias: torch.Tensor         # [3 * heads_local * head_dim]
    o_weight: torch.Tensor         # [1536, heads_local * head_dim]
    o_bias: torch.Tensor           # [1536] (replicated; added after all-reduce)
    post_norm_w: torch.Tensor      # [1536]
    post_norm_b: torch.Tensor      # [1536]
    fc1_weight: torch.Tensor       # [inter_local, 1536]
    fc1_bias: torch.Tensor         # [inter_local]
    fc2_weight: torch.Tensor       # [1536, inter_local]
    fc2_bias: torch.Tensor         # [1536] (replicated; added after all-reduce)
    heads_local: int
    head_dim: int
    eps: float

    def forward(self, x: torch.Tensor, lengths: list[int], *, collectives=None) -> torch.Tensor:
        hidden = int(x.shape[-1])
        qkv_dim = self.heads_local * self.head_dim

        normed = F.layer_norm(x, (hidden,), self.input_norm_w, self.input_norm_b, self.eps)
        qkv = F.linear(normed, self.qkv_weight, self.qkv_bias)
        q, k, v = qkv.split(qkv_dim, dim=-1)
        q = q.view(-1, self.heads_local, self.head_dim)
        k = k.view(-1, self.heads_local, self.head_dim)
        v = v.view(-1, self.heads_local, self.head_dim)

        if len(lengths) == 1:
            # [1, H, S, D] -> unmasked Flash/cuDNN SDPA
            qt = q.transpose(0, 1).unsqueeze(0)
            kt = k.transpose(0, 1).unsqueeze(0)
            vt = v.transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(qt, kt, vt, is_causal=False)
            attn = attn[0].transpose(0, 1).reshape(-1, qkv_dim)
        else:
            parts = []
            offset = 0
            for seg in lengths:
                end = offset + seg
                qt = q[offset:end].transpose(0, 1).unsqueeze(0)
                kt = k[offset:end].transpose(0, 1).unsqueeze(0)
                vt = v[offset:end].transpose(0, 1).unsqueeze(0)
                part = F.scaled_dot_product_attention(qt, kt, vt, is_causal=False)
                parts.append(part[0].transpose(0, 1).reshape(seg, qkv_dim))
                offset = end
            attn = torch.cat(parts, dim=0)

        attn_out = F.linear(attn, self.o_weight)
        attn_out = _vit_all_reduce(collectives, attn_out) + self.o_bias
        x = x + attn_out

        normed = F.layer_norm(x, (hidden,), self.post_norm_w, self.post_norm_b, self.eps)
        h = F.gelu(F.linear(normed, self.fc1_weight, self.fc1_bias), approximate="none")
        mlp_out = F.linear(h, self.fc2_weight)
        mlp_out = _vit_all_reduce(collectives, mlp_out) + self.fc2_bias
        return x + mlp_out


@dataclass(frozen=True)
class Hy4VisionPerceive:
    """TP-sharded `rmsnorm_mlp_adapter` 2x2 spatial merger with learned row-end newline."""

    norm_weight: torch.Tensor      # [1536]
    proj0_weight: torch.Tensor     # [p_local, 1536, 2, 2]
    proj0_bias: torch.Tensor       # [p_local]
    proj2_weight: torch.Tensor     # [6144, p_local, 1, 1]
    proj2_bias: torch.Tensor       # [6144] (replicated; added after all-reduce)
    image_newline: torch.Tensor    # [6144]
    merge_size: int
    eps: float
    use_image_newline_token: bool = True

    def forward(self, states: torch.Tensor, *, collectives=None) -> torch.Tensor:
        """Project `[t, h, w, 1536]` -> `[t * (h//2) * (w//2 + 1), 6144]`."""
        t, h, w, d = (int(v) for v in states.shape)
        dtype = states.dtype
        normed = rms_norm(states.reshape(-1, d), self.norm_weight, self.eps).view(t, h, w, d)
        x = normed.permute(0, 3, 1, 2).contiguous()  # [t, 1536, h, w]
        x = F.conv2d(x, self.proj0_weight, self.proj0_bias, stride=self.merge_size)
        x = F.gelu(x, approximate="none")
        # 1x1 Conv2d without bias -> reduce across TP -> add replicated bias.
        x = F.conv2d(x, self.proj2_weight, bias=None)
        b, out_c, mh, mw = (int(v) for v in x.shape)
        x = x.permute(0, 2, 3, 1).contiguous().reshape(-1, out_c)
        x = _vit_all_reduce(collectives, x) + self.proj2_bias.to(dtype)
        x = x.view(b, mh, mw, out_c)
        if self.use_image_newline_token:
            nl = self.image_newline.to(dtype).view(1, 1, 1, out_c).expand(b, mh, 1, out_c)
            x = torch.cat((x, nl), dim=2)
        return x.reshape(-1, out_c)


@dataclass
class Hy4VisionTower:
    """Complete TP-sharded Hy4 ViT + perceive projector on one rank."""

    config: dict
    embeddings: Hy4VisionPatchEmbed
    layers: tuple[Hy4VisionLayer, ...]
    perceive: Hy4VisionPerceive
    device: torch.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embeddings.patch_weight.dtype

    @classmethod
    def build(cls, builder) -> "Hy4VisionTower":
        """Load all 649 `vit.*` tensors through `builder`, TP-sharded per `builder.sharding`."""
        cfg = builder.config
        if not cfg.has_vision:
            raise ValueError("checkpoint config declares no vision_config")
        vc = cfg.text["vision_config"]
        hidden = int(vc["hidden_size"])
        inter = int(vc["intermediate_size"])
        out_hidden = int(vc["out_hidden_size"])
        num_layers = int(vc["num_hidden_layers"])
        num_heads = int(vc["num_attention_heads"])
        head_dim = hidden // num_heads
        patch_size = int(vc["patch_size"])
        num_channels = int(vc.get("num_channels", 3))
        merge_size = int(vc.get("spatial_merge_size", DEFAULT_MERGE_SIZE))
        max_image = int(vc.get("max_image_size", 2048))
        pos_edge = max_image // patch_size
        eps = float(vc.get("rms_norm_eps", 1e-5))
        projector_type = vc.get("projector_type", "rmsnorm_mlp_adapter")
        if projector_type != "rmsnorm_mlp_adapter":
            raise ValueError(f"Unsupported Hy4 vision projector_type={projector_type!r}")
        if vc.get("use_2d_rope", False):
            raise ValueError("Hy4 vision tower with use_2d_rope=True is not supported by this loader")
        if int(vc.get("cat_extra_token", 0)) != 0:
            raise ValueError("Hy4 vision tower with cat_extra_token!=0 is not supported by this loader")

        sharding = builder.sharding
        h_first, h_last = sharding.vision_head_range
        heads_local = h_last - h_first
        qkv_range = (h_first * head_dim, h_last * head_dim)
        inter_range = sharding.vision_inter_range
        perceive_hidden = int(vc.get("perceive_intermediate_size") or (hidden * merge_size * merge_size))
        p_first, p_last = sharding.vision_perceive_range

        # Embeddings (replicated).
        patch_w = builder.tensor("vit.embeddings.patch_embedding.weight", (hidden, num_channels, patch_size, patch_size))
        patch_b = builder.tensor("vit.embeddings.patch_embedding.bias", (hidden,))
        pos_w = builder.tensor("vit.embeddings.position_embedding.weight", (pos_edge * pos_edge + 1, hidden))
        embeddings = Hy4VisionPatchEmbed(
            patch_weight=patch_w,
            patch_bias=patch_b,
            pos_weight=pos_w,
            patch_size=patch_size,
            num_channels=num_channels,
            position_edge=pos_edge,
            interpolate_mode=str(vc.get("interpolate_mode", "bilinear")),
        )

        # 40 ViT layers (head-sharded attention, intermediate-sharded MLP).
        layers = []
        for idx in range(num_layers):
            lp = f"vit.layers.{idx}"
            in_w = builder.tensor(f"{lp}.input_layernorm.weight", (hidden,))
            in_b = builder.tensor(f"{lp}.input_layernorm.bias", (hidden,))
            post_w = builder.tensor(f"{lp}.post_attention_layernorm.weight", (hidden,))
            post_b = builder.tensor(f"{lp}.post_attention_layernorm.bias", (hidden,))

            qw = builder.matrix(f"{lp}.self_attn.q_proj", (hidden, hidden), row_range=qkv_range)
            kw = builder.matrix(f"{lp}.self_attn.k_proj", (hidden, hidden), row_range=qkv_range)
            vw = builder.matrix(f"{lp}.self_attn.v_proj", (hidden, hidden), row_range=qkv_range)
            qb = builder.tensor(f"{lp}.self_attn.q_proj.bias", (hidden,), extent=(slice(*qkv_range),))
            kb = builder.tensor(f"{lp}.self_attn.k_proj.bias", (hidden,), extent=(slice(*qkv_range),))
            vb = builder.tensor(f"{lp}.self_attn.v_proj.bias", (hidden,), extent=(slice(*qkv_range),))
            qkv_w = torch.cat((qw, kw, vw), dim=0).contiguous()
            qkv_b = torch.cat((qb, kb, vb), dim=0).contiguous()

            ow = builder.matrix(f"{lp}.self_attn.o_proj", (hidden, hidden), column_range=qkv_range)
            ob = builder.tensor(f"{lp}.self_attn.o_proj.bias", (hidden,))

            fc1_w = builder.matrix(f"{lp}.mlp.dense_h_to_4h", (inter, hidden), row_range=inter_range)
            fc1_b = builder.tensor(f"{lp}.mlp.dense_h_to_4h.bias", (inter,), extent=(slice(*inter_range),))
            fc2_w = builder.matrix(f"{lp}.mlp.dense_4h_to_h", (hidden, inter), column_range=inter_range)
            fc2_b = builder.tensor(f"{lp}.mlp.dense_4h_to_h.bias", (hidden,))

            layers.append(Hy4VisionLayer(
                input_norm_w=in_w, input_norm_b=in_b,
                qkv_weight=qkv_w, qkv_bias=qkv_b,
                o_weight=ow, o_bias=ob,
                post_norm_w=post_w, post_norm_b=post_b,
                fc1_weight=fc1_w, fc1_bias=fc1_b,
                fc2_weight=fc2_w, fc2_bias=fc2_b,
                heads_local=heads_local, head_dim=head_dim, eps=eps,
            ))

        # Perceive 2x2 spatial-merge projector (intermediate channels TP-sharded).
        p_norm = builder.tensor("vit.perceive.norm.weight", (hidden,))
        p0_w = builder.tensor(
            "vit.perceive.proj.0.weight",
            (perceive_hidden, hidden, merge_size, merge_size),
            extent=(slice(p_first, p_last), slice(None), slice(None), slice(None)),
        )
        p0_b = builder.tensor(
            "vit.perceive.proj.0.bias",
            (perceive_hidden,),
            extent=(slice(p_first, p_last),),
        )
        p2_w = builder.tensor(
            "vit.perceive.proj.2.weight",
            (out_hidden, perceive_hidden, 1, 1),
            extent=(slice(None), slice(p_first, p_last), slice(None), slice(None)),
        )
        p2_b = builder.tensor("vit.perceive.proj.2.bias", (out_hidden,))
        img_nl = builder.tensor("vit.perceive.image_newline", (out_hidden,))
        perceive = Hy4VisionPerceive(
            norm_weight=p_norm,
            proj0_weight=p0_w,
            proj0_bias=p0_b,
            proj2_weight=p2_w,
            proj2_bias=p2_b,
            image_newline=img_nl,
            merge_size=merge_size,
            eps=eps,
            use_image_newline_token=bool(vc.get("use_image_newline_token", True)),
        )
        return cls(
            config=dict(vc),
            embeddings=embeddings,
            layers=tuple(layers),
            perceive=perceive,
            device=builder.loader.device,
        )

    @torch.no_grad()
    def forward_batch(
        self,
        pixel_values: torch.Tensor,
        grid_thw: list[tuple[int, int, int]],
        *,
        collectives=None,
    ) -> list[torch.Tensor]:
        """Encode one microbatch of images into projected `[N_tokens_i, 6144]` embeddings."""
        grids = [(int(t), int(h), int(w)) for t, h, w in grid_thw]
        lengths = [h * w for t, h, w in grids for _ in range(t)]
        if not lengths or min(lengths) <= 0 or sum(lengths) != int(pixel_values.shape[0]):
            raise ValueError(
                f"pixel_values rows {int(pixel_values.shape[0])} != grid patch sum {sum(lengths)}"
            )
        hidden = self.embeddings.forward(pixel_values, grids)
        for layer in self.layers:
            hidden = layer.forward(hidden, lengths, collectives=collectives)
        outputs = []
        offset = 0
        for t, h, w in grids:
            span = t * h * w
            states = hidden[offset:offset + span].reshape(t, h, w, -1)
            offset += span
            outputs.append(self.perceive.forward(states, collectives=collectives))
        return outputs

    @torch.no_grad()
    def encode_u8_images(
        self,
        u8_images: list[torch.Tensor],
        grid_thw: list[tuple[int, int, int]],
        *,
        collectives=None,
        max_patches_per_batch: int = DEFAULT_VIT_MICROBATCH_PATCHES,
    ) -> torch.Tensor:
        """Encode resized `[3, H, W]` uint8 images in bounded patch microbatches -> `[N_vis, 6144]`."""
        if len(u8_images) != len(grid_thw):
            raise ValueError("u8_images and grid_thw counts must match")
        if not u8_images:
            out_dim = int(self.config["out_hidden_size"])
            return torch.empty((0, out_dim), dtype=self.dtype, device=self.device)

        patch_size = int(self.embeddings.patch_size)
        all_embeds = []
        i = 0
        n = len(u8_images)
        while i < n:
            batch_u8 = []
            batch_grids = []
            batch_patches = 0
            while i < n:
                t, h, w = (int(v) for v in grid_thw[i])
                patches = t * h * w
                if batch_u8 and batch_patches + patches > max_patches_per_batch:
                    break
                batch_u8.append(u8_images[i])
                batch_grids.append((t, h, w))
                batch_patches += patches
                i += 1
            pixels = u8_to_pixel_values(
                batch_u8,
                patch_size=patch_size,
                device=self.device,
                dtype=self.dtype,
            )
            all_embeds.extend(self.forward_batch(pixels, batch_grids, collectives=collectives))
            del pixels
        return torch.cat(all_embeds, dim=0)

    @torch.no_grad()
    def warm_up(self, *, collectives=None) -> None:
        """Run one minimal `64x64` forward at boot so cuDNN/SDPA workspaces settle in Phase A."""
        patch_size = int(self.embeddings.patch_size)
        merge_size = int(self.perceive.merge_size)
        side = max(64, patch_size * merge_size * 2)
        dummy = torch.zeros((3, side, side), dtype=torch.uint8)
        grid = [(1, side // patch_size, side // patch_size)]
        out = self.encode_u8_images([dummy], grid, collectives=collectives)
        del out
