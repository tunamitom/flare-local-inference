# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Hy4 three-tier prefix cache (``ignition.recipes.hy4.prefix_cache``).

These tests pin the correctness contract of the prefix cache: chained BLAKE2b
block keys over token ids and image digests, bit-exact pack/unpack through
pinned host RAM and an ``O_DIRECT`` per-rank disk file, per-slot checksum
rejection, LRU/refcount-bounded tier budgets, non-contiguous save plans,
multimodal image-span hit clamping, Tier-1 GPU reuse, short-KV reconstruction,
and Tier-3 restart persistence.

Contract assumptions:
- ``Hy4PrefixCache.__init__`` accepts fractional GB budgets; per-rank slot counts
  derive from ``ram_gb * 1024**3 // world // block_bytes`` and
  ``disk_gb * 10**9 // world // block_bytes``.
- ``lookup_rank0(block_keys, max_hit_tokens, image_spans=...)`` enforces
  Invariant 1 (at least one uncached tail token) and Invariant 3.3 (never
  splitting an image span).
- ``plan_save_rank0(block_keys, skip_blocks)`` records exact GPU ``row_blocks``
  so already-cached blocks in the middle of a sequence are skipped without
  shifting subsequent row indices.
- ``flush_and_close()`` closes the pools (graceful shutdown path), so mid-test
  drains use the writer's ``wait_idle``.
- Tier-2 pinned RAM and GPU staging require CUDA, so the store tests skip when
  ``CUDA_VISIBLE_DEVICES`` is unset.
"""

import hashlib
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

BLOCK_TOKENS = 1024
BLOCK_BYTES = 7_237_632  # 78*128*656 records + 21*128*256 index bytes
WORLD = 8
LOCAL_SLOTS_PER_BLOCK = BLOCK_TOKENS // WORLD  # 128
RECORD_LAYERS = tuple(range(78))
INDEX_OWNERS = tuple(range(21))
LATENT_RECORD_BYTES = 656
INDEX_HEAD_DIM = 128
IMAGE_TOKEN_ID = 151_655  # any out-of-vocabulary marker; the cache must not special-case it


def _require_module():
    from ignition.recipes.hy4 import prefix_cache as module
    return module


def _require_store():
    """Skip unless the Tier-2/Tier-3 paths can run: module present and CUDA visible.

    Pinned host RAM (``pin_memory``) and the GPU staging buffer need a CUDA
    context, so the store tests only run when ``CUDA_VISIBLE_DEVICES`` is set
    (plan section 6 Phase 1: ``CUDA_VISIBLE_DEVICES=5``).
    """
    module = _require_module()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.skip("prefix cache store tests require CUDA_VISIBLE_DEVICES (pinned RAM + GPU staging)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return module


def _img_hash(payload: bytes) -> bytes:
    """Per-image digest exactly as the serve computes it (plan section 3, invariant 3)."""
    return hashlib.blake2b(payload, digest_size=16).digest()


def _namespace(seed: bytes) -> bytes:
    return hashlib.blake2b(seed, digest_size=32).digest()


class _FakeHy4Cache:
    """Per-rank KV tables with the ``Hy4Cache`` geometry of plan section 2.

    ``records`` are ``uint8`` ``[pages, 64, 656]`` tensors (flat slot index
    ``base_of(row) + j`` after ``view(-1, 656)``); ``index`` entries are
    ``bfloat16`` ``[rows * local_capacity, 128]``. 78 record layers and 21
    indexer owners so one block is exactly ``BLOCK_BYTES`` per rank.
    """

    def __init__(self, *, rows: int, blocks_per_row: int, device):
        self.device = device
        self.page_size = 64
        self.world = WORLD
        self.local_slots = blocks_per_row * LOCAL_SLOTS_PER_BLOCK
        flat = rows * self.local_slots
        # Match Hy4Cache.allocate (ignition/recipes/hy4/decoder.py:225-228):
        # fused records are paged as (pages, page_size, 656) with
        # pages = ceil(flat / page_size), so view(-1, 656) exposes exactly ONE
        # 656-byte row per local slot. prefix_cache._pack_staging /
        # _unpack_staging index these flat rows as [base + j0 : base + j0 + n]
        # with n = LOCAL_SLOTS_PER_BLOCK = 128 rows per block.
        pages = -(-flat // self.page_size)
        self.records = {
            layer: torch.zeros(pages, self.page_size, LATENT_RECORD_BYTES,
                               dtype=torch.uint8, device=device)
            for layer in RECORD_LAYERS
        }
        self.index = {
            owner: torch.zeros(flat, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=device)
            for owner in INDEX_OWNERS
        }
        self.short = {}
        self.short_index = {}

    def base_of(self, row: int) -> int:
        return row * self.local_slots


class _FakeDecoder:
    """Minimum decoder surface the prefix cache touches outside forward."""

    def __init__(self, cache):
        self.cache = cache
        self.need_absorb = False
        self.appended = []

    def append(self, rows, n_tokens):
        self.appended.append((tuple(rows), n_tokens))


def _fake_ctx(device):
    return SimpleNamespace(dist=None, device=device, rank=0, world=WORLD)


def _ram_gb(slots: int) -> float:
    # Per-rank budget: the pool sizes from ram_gb * 1024**3 // world.
    return (slots * BLOCK_BYTES * WORLD + 1) / 1024**3


def _disk_gb(slots: int) -> float:
    # Tier 3 budgets in decimal GB (plan section 4.4), also split over the world.
    return (slots * BLOCK_BYTES * WORLD + 1) / 10**9


def _make_store(module, tmp_path, *, rows, blocks_per_row, ram_slots, disk_slots):
    """Build (decoder, prefix cache, cache_dir) with a small pinned-RAM and disk budget."""
    device = torch.device("cuda")
    cache = _FakeHy4Cache(rows=rows, blocks_per_row=blocks_per_row, device=device)
    decoder = _FakeDecoder(cache)
    cache_dir = Path(tmp_path) / "prefix-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    store = module.Hy4PrefixCache(
        rank=0,
        world=WORLD,
        block_tokens=BLOCK_TOKENS,
        ram_gb=_ram_gb(ram_slots),
        disk_gb=_disk_gb(disk_slots),
        cache_dir=str(cache_dir),
        ctx=_fake_ctx(device),
        decoder=decoder,
        dist_group=None,
    )
    return cache, decoder, store, cache_dir


def _fill_row_block(cache, row, block_idx, generator):
    """Write deterministic random KV into ``[block_idx*128, (block_idx+1)*128)`` of ``row``.

    Returns the per-layer payload copies so a later restore can be compared
    byte-for-byte against what was packed.
    """
    j0 = cache.base_of(row) + block_idx * LOCAL_SLOTS_PER_BLOCK
    n = LOCAL_SLOTS_PER_BLOCK
    expected = {}
    for layer, table in cache.records.items():
        # One 656-byte row per local slot (see _FakeHy4Cache): the payload is
        # (n, 656) and lands directly in the n-row flat slice [j0:j0+n].
        payload = torch.randint(0, 256, (n, LATENT_RECORD_BYTES),
                                dtype=torch.uint8, device=table.device, generator=generator)
        table.view(-1, LATENT_RECORD_BYTES)[j0:j0 + n] = payload
        expected[("records", layer)] = payload
    for owner, table in cache.index.items():
        payload = torch.randint(0, 256, (n, INDEX_HEAD_DIM * 2),
                                dtype=torch.uint8, device=table.device, generator=generator)
        table.view(torch.uint8).view(-1, INDEX_HEAD_DIM * 2)[j0:j0 + n] = payload
        expected[("index", owner)] = payload
    return expected


def _row_block_snapshot(cache, row, block_idx):
    j0 = cache.base_of(row) + block_idx * LOCAL_SLOTS_PER_BLOCK
    n = LOCAL_SLOTS_PER_BLOCK
    snap = {}
    for layer, table in cache.records.items():
        snap[("records", layer)] = table.view(-1, LATENT_RECORD_BYTES)[j0:j0 + n].clone()
    for owner, table in cache.index.items():
        snap[("index", owner)] = (
            table.view(torch.uint8).view(-1, INDEX_HEAD_DIM * 2)[j0:j0 + n].clone()
        )
    return snap


def _assert_snapshots_equal(actual, expected):
    assert set(actual) == set(expected)
    for key in expected:
        assert torch.equal(actual[key], expected[key]), f"block payload mismatch for {key}"


def _zero_all(cache):
    for table in cache.records.values():
        table.zero_()
    for table in cache.index.values():
        table.zero_()


def _drain(store, timeout=120):
    """Wait for the async Tier-3 writer to finish queued spills.

    ``flush_and_close`` is the SIGTERM path (it closes the pools), so tests
    drain the writer directly and close in teardown.
    """
    writer = getattr(store, "_writer", None)
    if writer is not None:
        writer.wait_idle(timeout=timeout)


def _save_run(store, decoder, keys, *, skip_blocks, row=0):
    """plan_save_rank0 + save_rank for one contiguous run starting at ``skip_blocks``."""
    plan = store.plan_save_rank0(keys, skip_blocks)
    n = int(plan.get("blocks", 0))
    if n:
        store.save_rank(decoder, row, plan)
        _drain(store)
    return n


def _save_all(store, decoder, keys, *, row=0):
    """Save every key, one full-RAM run at a time (eviction frees slots between runs)."""
    saved = 0
    for _ in range(4 * len(keys) + 8):
        n = _save_run(store, decoder, keys, skip_blocks=saved, row=row)
        saved += n
        if saved >= len(keys):
            return saved
        if n == 0:
            _drain(store)  # let in-flight spills clear the spilling flag
            n = _save_run(store, decoder, keys, skip_blocks=saved, row=row)
            saved += n
            if n == 0:
                break
    assert saved >= len(keys), f"only {saved}/{len(keys)} blocks fit the save pipeline"
    return saved


def _close_quietly(store):
    try:
        store.flush_and_close()
    except Exception:
        pass


def _disk_files(cache_dir):
    return sorted(Path(cache_dir).rglob("r0.dat"))


# ---------------------------------------------------------------------------
# Case 1 (plan section 6 Phase 1.1): hash chaining and isolation.
# ---------------------------------------------------------------------------

def test_block_key_hash_chaining_and_isolation():
    module = _require_module()

    # The per-rank block payload is exactly 78*128*656 + 21*128*256 bytes and
    # an exact 4 KiB multiple, so O_DIRECT strides need no padding (plan 4.1).
    assert 78 * 128 * 656 + 21 * 128 * 256 == BLOCK_BYTES
    assert BLOCK_BYTES % 4096 == 0
    if getattr(module, "BLOCK_BYTES", None) is not None:
        assert module.BLOCK_BYTES == BLOCK_BYTES

    ns = _namespace(b"hy4-pc-ns-a")
    base = list(range(2 * BLOCK_TOKENS))
    keys_a = module.compute_block_keys(ns, base + [7] * BLOCK_TOKENS)
    keys_b = module.compute_block_keys(ns, base + [9] * BLOCK_TOKENS)

    # Identical 2-block prefix + different suffix shares blocks 0..1 exactly.
    assert len(keys_a) == 3 and len(keys_b) == 3
    assert keys_a[:2] == keys_b[:2]
    assert keys_a[2] != keys_b[2]
    assert all(len(k) == 32 for k in keys_a)  # BLAKE2b-256 digests

    # A differing token at index 0 invalidates every chained block.
    keys_c = module.compute_block_keys(ns, [base[0] + 1] + base[1:] + [7] * BLOCK_TOKENS)
    assert all(c != a for c, a in zip(keys_c, keys_a))

    # A different namespace invalidates every block even for identical tokens.
    keys_d = module.compute_block_keys(_namespace(b"hy4-pc-ns-b"), base + [7] * BLOCK_TOKENS)
    assert all(d != a for d, a in zip(keys_d, keys_a))

    # Chaining is parent-sensitive: identical block contents under a different
    # predecessor hash differently (prefix code, not per-block content hash).
    tail = list(range(BLOCK_TOKENS, 2 * BLOCK_TOKENS))
    solo = module.compute_block_keys(ns, tail)
    chained = keys_a[1]
    assert solo[0] != chained


# ---------------------------------------------------------------------------
# Case 2 (plan section 6 Phase 1.2): multimodal differentiation and the
# image-span hit-boundary rule.
# ---------------------------------------------------------------------------

def test_multimodal_image_hashes_differentiate_and_boundary_never_splits_image():
    module = _require_module()
    ns = _namespace(b"hy4-pc-mm")

    # One image span [1900, 2200) straddles the block boundary at token 2048;
    # block 0 holds no image bytes.
    ids = list(range(3 * BLOCK_TOKENS + 1))
    ids[1900:2200] = [IMAGE_TOKEN_ID] * 300
    span = (1900, 2200)

    hash_a = _img_hash(bytes(range(256)) * 40)
    hash_b = _img_hash(bytes(range(255, -1, -1)) * 40)
    assert hash_a != hash_b

    keys_a = module.compute_block_keys(ns, ids, image_spans=[span], image_hashes=[hash_a])
    keys_b = module.compute_block_keys(ns, ids, image_spans=[span], image_hashes=[hash_b])
    keys_plain = module.compute_block_keys(ns, ids)
    assert len(keys_a) == 3

    # Same tokens, same image bytes -> identical keys (deterministic, no collision).
    keys_a2 = module.compute_block_keys(ns, ids, image_spans=[span], image_hashes=[hash_a])
    assert keys_a == keys_a2
    # Same tokens, different image bytes -> every block overlapping the span
    # differs (zero collision); the image-free block 0 is untouched.
    assert keys_a[0] == keys_b[0] == keys_plain[0]
    assert keys_a[1] != keys_b[1]
    assert keys_a[2] != keys_b[2]
    # Image content also differentiates from the image-free sequence.
    assert keys_a[1] != keys_plain[1]
    assert keys_a[2] != keys_plain[2]

    # The hit boundary must never land strictly inside an image span (plan
    # section 3, invariant 3.3): a boundary inside the image rounds down to
    # the image's block-aligned start, and Invariant 1 keeps >= 1 uncached
    # tail token at a multiple of block_tokens.
    clamp = getattr(module, "clamp_hit_tokens", None)
    assert callable(clamp), "clamp_hit_tokens is part of the public contract"
    # A hit covering the whole image stands; a hit landing at 2048 sits
    # strictly inside the span and rounds down to the span's block-aligned
    # start (1900 // 1024) * 1024 = 1024.
    assert clamp(3 * BLOCK_TOKENS, len(ids), [span]) == 3 * BLOCK_TOKENS
    assert clamp(2 * BLOCK_TOKENS, len(ids), [span]) == BLOCK_TOKENS
    assert clamp(3 * BLOCK_TOKENS, len(ids), []) == 3 * BLOCK_TOKENS
    assert clamp(BLOCK_TOKENS, len(ids), []) == BLOCK_TOKENS
    # A tail-clamped hit of 2048 still never splits the image.
    assert clamp(3 * BLOCK_TOKENS, 2400, [span]) == BLOCK_TOKENS
    # Back-to-back images sharing block boundaries must iterate to a fixed
    # point so rounding down from image k never lands strictly inside image k-1.
    back_to_back = [(10 + i * 4162, 10 + i * 4162 + 4160) for i in range(8)]
    # Hit inside image 7 cascades cleanly down to 0 (none of images 0..7 split).
    assert clamp(32 * BLOCK_TOKENS, 33346, back_to_back) == 0
    # Hit covering all 8 images plus >=1 trailing block preserves all 8 images.
    assert clamp(33 * BLOCK_TOKENS, 34000, back_to_back) == 33 * BLOCK_TOKENS
    # A 1200-token text gap between image groups lets the first group survive.
    gapped = [(10, 4170), (5400, 9560)]
    assert clamp(9 * BLOCK_TOKENS, 9600, gapped) == 5 * BLOCK_TOKENS


# ---------------------------------------------------------------------------
# Case 3 (plan section 6 Phase 1.3): pack/unpack bit-exactness through
# pinned RAM and an O_DIRECT disk file.
# ---------------------------------------------------------------------------

def test_pack_unpack_round_trip_is_bit_exact_through_pinned_ram_and_direct_disk(tmp_path):
    module = _require_store()
    ns = _namespace(b"hy4-pc-pack")
    cache, decoder, store, cache_dir = _make_store(
        module, tmp_path, rows=2, blocks_per_row=2, ram_slots=1, disk_slots=4
    )
    try:
        assert store.block_bytes == BLOCK_BYTES
        assert store.num_ram_slots == 1 and store.num_disk_slots == 4

        ids = list(range(2 * BLOCK_TOKENS + 1))  # last token stays uncached
        keys = module.compute_block_keys(ns, ids)
        generator = torch.Generator(device="cuda").manual_seed(3)
        originals = {b: _fill_row_block(cache, 0, b, generator) for b in range(2)}

        # One RAM slot: block 0 spills to Tier 3, block 1 keeps the slot.
        assert _save_run(store, decoder, keys, skip_blocks=0) == 1
        assert _save_run(store, decoder, keys, skip_blocks=1) == 1
        assert _disk_files(cache_dir), "no r0.dat written under the cache directory"

        _zero_all(cache)
        plan = store.lookup_rank0(keys, max_hit_tokens=2 * BLOCK_TOKENS + 1)
        assert plan.get("hit_tokens", 0) == 2 * BLOCK_TOKENS
        restored = store.restore_rank(
            decoder, 1, plan, total_tokens=2 * BLOCK_TOKENS + 1, short_capacity=0
        )
        assert restored == 2 * BLOCK_TOKENS
        assert decoder.appended[-1] == ((1,), 2 * BLOCK_TOKENS)

        # Restored to a different row_base — block 0 from the disk file, block
        # 1 from the pinned RAM slot — byte-for-byte identical to the source.
        for block_idx in range(2):
            _assert_snapshots_equal(_row_block_snapshot(cache, 1, block_idx),
                                    originals[block_idx])
    finally:
        _close_quietly(store)


# ---------------------------------------------------------------------------
# Case 4 (plan section 6 Phase 1.4): checksum rejection.
# ---------------------------------------------------------------------------

def test_disk_checksum_mismatch_evicts_block_and_falls_back_to_recompute(tmp_path):
    module = _require_store()
    ns = _namespace(b"hy4-pc-csum")
    cache, decoder, store, cache_dir = _make_store(
        module, tmp_path, rows=2, blocks_per_row=1, ram_slots=1, disk_slots=4
    )
    try:
        ids = list(range(BLOCK_TOKENS + 1))
        keys = module.compute_block_keys(ns, ids)
        generator = torch.Generator(device="cuda").manual_seed(4)
        original = _fill_row_block(cache, 0, 0, generator)

        assert _save_all(store, decoder, keys) == 1
        # Force the block out of the single RAM slot with an unrelated block,
        # so the lookup below is a Tier-3 (disk) hit.
        extra_keys = module.compute_block_keys(_namespace(b"hy4-pc-csum-extra"),
                                               list(range(BLOCK_TOKENS + 1)))
        _fill_row_block(cache, 0, 0, generator)
        assert _save_run(store, decoder, extra_keys, skip_blocks=0) == 1

        plan = store.lookup_rank0(keys, max_hit_tokens=BLOCK_TOKENS + 1)
        assert plan.get("hit_tokens", 0) == BLOCK_TOKENS
        disk_slots = [s for s in (plan.get("disk_slots") or []) if s is not None]
        assert disk_slots, "block expected on Tier-3 after RAM eviction"

        # Flip one byte in the payload of the block's slot in r0.dat.
        dat = next(iter(_disk_files(cache_dir)))
        stride = getattr(store.disk, "stride", BLOCK_BYTES)
        offset = disk_slots[0] * stride + stride // 2
        with open(dat, "rb+") as fh:
            fh.seek(offset)
            byte = fh.read(1)
            fh.seek(offset)
            fh.write(bytes([(byte[0] ^ 0xA5)]))

        _zero_all(cache)
        # A corrupted block must never reach the KV tables: restore_rank
        # verifies the per-slot checksum and falls back to recomputation
        # (honored hit 0) without raising.
        plan2 = store.lookup_rank0(keys, max_hit_tokens=BLOCK_TOKENS + 1)
        if plan2.get("hit_tokens", 0) > 0:
            restored = store.restore_rank(
                decoder, 1, plan2, total_tokens=BLOCK_TOKENS + 1, short_capacity=0
            )
            assert restored == 0, "restore honored a checksum-failed disk block"
        snapshot = _row_block_snapshot(cache, 1, 0)
        assert not torch.equal(snapshot[("records", RECORD_LAYERS[0])],
                               original[("records", RECORD_LAYERS[0])]), \
            "corrupted KV was served from disk"
        # The bad block is evicted: a later lookup misses cleanly.
        plan3 = store.lookup_rank0(keys, max_hit_tokens=BLOCK_TOKENS + 1)
        assert plan3.get("hit_tokens", 0) == 0
    finally:
        _close_quietly(store)


# ---------------------------------------------------------------------------
# Case 5 (plan section 6 Phase 1.5): eviction, refcount safety, hard budgets.
# ---------------------------------------------------------------------------

def test_ram_and_disk_eviction_respect_lru_refcounts_and_hard_budgets(tmp_path):
    module = _require_store()
    ns = _namespace(b"hy4-pc-evict")
    ram_slots, disk_slots = 2, 8
    n_blocks = 6
    cache, decoder, store, cache_dir = _make_store(
        module, tmp_path, rows=2, blocks_per_row=n_blocks,
        ram_slots=ram_slots, disk_slots=disk_slots,
    )
    try:
        assert store.num_ram_slots == ram_slots and store.num_disk_slots == disk_slots
        ids = list(range(n_blocks * BLOCK_TOKENS + 1))
        keys = module.compute_block_keys(ns, ids)
        generator = torch.Generator(device="cuda").manual_seed(5)
        originals = {b: _fill_row_block(cache, 0, b, generator) for b in range(n_blocks)}

        # 6 blocks through a 2-slot RAM tier: LRU eviction to Tier 3.
        assert _save_all(store, decoder, keys) == n_blocks

        # LRU order: newest blocks still warm in RAM, oldest spilled to disk.
        newest = store.lookup_rank0(keys[-1:], max_hit_tokens=BLOCK_TOKENS + 1)
        assert newest.get("hit_tokens", 0) == BLOCK_TOKENS
        assert any(s is not None for s in newest.get("ram_slots") or []), \
            "newest block should still hold a RAM slot"
        assert store.restore_rank(
            decoder, 1, newest, total_tokens=BLOCK_TOKENS + 1, short_capacity=0
        ) == BLOCK_TOKENS

        oldest = store.lookup_rank0(keys[:1], max_hit_tokens=BLOCK_TOKENS + 1)
        assert oldest.get("hit_tokens", 0) == BLOCK_TOKENS
        assert any(s is not None for s in oldest.get("disk_slots") or []), \
            "oldest block should have spilled to disk"
        assert all(s is None for s in oldest.get("ram_slots") or []) or \
            any(s is not None for s in oldest.get("promote_ram_slots") or []), \
            "a freshly promoted slot must be marked in promote_ram_slots"
        assert store.restore_rank(
            decoder, 1, oldest, total_tokens=BLOCK_TOKENS + 1, short_capacity=0
        ) == BLOCK_TOKENS

        # Refcount safety: hold the oldest block's plan (its promoted RAM slot
        # carries a live reader's refcount), apply eviction pressure with four
        # more saves, then restore through the held plan. The referenced
        # bytes must survive intact — a slot with a live reference is never
        # recycled to a new block.
        held = store.lookup_rank0(keys[:1], max_hit_tokens=BLOCK_TOKENS + 1)
        assert held.get("hit_tokens", 0) == BLOCK_TOKENS
        assert any(s is not None for s in held.get("ram_slots") or []), \
            "oldest block should now be resident in RAM after promotion"
        extra_keys = module.compute_block_keys(_namespace(b"hy4-pc-evict-extra"),
                                               list(range(4 * BLOCK_TOKENS + 1)))
        for b in range(4):  # extra blocks occupy row blocks 0..3 for the pack
            _fill_row_block(cache, 0, b, generator)
        assert _save_all(store, decoder, extra_keys) == 4

        _zero_all(cache)
        restored = store.restore_rank(
            decoder, 1, held, total_tokens=BLOCK_TOKENS + 1, short_capacity=0
        )
        assert restored == BLOCK_TOKENS, \
            "held plan lost its block under eviction pressure (refcount violation)"
        _assert_snapshots_equal(_row_block_snapshot(cache, 1, 0), originals[0])

        # Hard disk budget: the flat per-rank file never exceeds its slot budget.
        budget = store.num_disk_slots * store.disk.stride
        for dat in _disk_files(cache_dir):
            assert os.path.getsize(dat) <= budget, \
                f"{dat} exceeds the {budget}-byte disk budget"
    finally:
        _close_quietly(store)


# ---------------------------------------------------------------------------
# Regression tests for non-contiguous saves, refcount safety, image clamping,
# concurrent disk I/O, LRU ordering, namespace isolation, Tier 1, short KV,
# and restart persistence.
# ---------------------------------------------------------------------------

def test_non_contiguous_save_packs_exact_row_blocks(tmp_path):
    """When a middle block is already cached, subsequent row blocks pack from
    their true GPU row-block index rather than a shifted contiguous offset."""
    module = _require_store()
    ns = _namespace(b"hy4-pc-noncontig")
    cache, decoder, store, _ = _make_store(
        module, tmp_path, rows=2, blocks_per_row=3, ram_slots=4, disk_slots=4
    )
    try:
        ids = list(range(3 * BLOCK_TOKENS + 1))
        keys = module.compute_block_keys(ns, ids)
        gen = torch.Generator(device="cuda").manual_seed(11)
        originals = {b: _fill_row_block(cache, 0, b, gen) for b in range(3)}

        # Pre-seed block 1 alone so saving [0, 1, 2] skips block 1 and saves
        # non-contiguous row_blocks [0, 2].
        pre_plan = store.plan_save_rank0([keys[0], keys[1]], skip_blocks=1)
        assert pre_plan["row_blocks"] == [1]
        store.save_rank(decoder, 0, pre_plan)
        _drain(store)

        plan = store.plan_save_rank0(keys, skip_blocks=0)
        assert plan["row_blocks"] == [0, 2]
        assert plan["blocks"] == 2
        store.save_rank(decoder, 0, plan)
        _drain(store)

        _zero_all(cache)
        rplan = store.lookup_rank0(keys, max_hit_tokens=3 * BLOCK_TOKENS + 1)
        assert rplan["hit_tokens"] == 3 * BLOCK_TOKENS
        restored = store.restore_rank(
            decoder, 1, rplan, total_tokens=3 * BLOCK_TOKENS + 1, short_capacity=0
        )
        assert restored == 3 * BLOCK_TOKENS
        for b in range(3):
            _assert_snapshots_equal(_row_block_snapshot(cache, 1, b), originals[b])
    finally:
        _close_quietly(store)


def test_evict_ram_only_victim_and_single_plan_overflow_recover_slots(tmp_path):
    """Evicting a RAM-only victim (disk_slot=None) must never leak a refcount,
    and planning more blocks than RAM holds must not overwrite in-flight slots."""
    module = _require_store()
    ns = _namespace(b"hy4-pc-refleak")
    cache, decoder, store, _ = _make_store(
        module, tmp_path, rows=2, blocks_per_row=5, ram_slots=2, disk_slots=4
    )
    try:
        ids = list(range(5 * BLOCK_TOKENS + 1))
        keys = module.compute_block_keys(ns, ids)
        gen = torch.Generator(device="cuda").manual_seed(12)
        originals = {b: _fill_row_block(cache, 0, b, gen) for b in range(5)}

        # Save 2 blocks, then clear entry 0's disk_slot to simulate a RAM-only
        # entry that must spill on eviction.
        assert _save_run(store, decoder, keys[:2], skip_blocks=0) == 2
        with store._lock:
            e0 = store.index[keys[0]]
            old_d = e0.disk_slot
            e0.disk_slot = None
            store._free_disk_slot(old_d)

        # Saving 3 more blocks in one plan exceeds the 2-slot RAM budget:
        # evicting e0 queues an evict_op spill; in-flight pins protect new slots.
        plan = store.plan_save_rank0(keys, skip_blocks=2)
        assert 1 <= plan["blocks"] <= 2
        assert plan["evict_ops"], "RAM-only victim must emit an evict_op"
        store.save_rank(decoder, 0, plan)
        _drain(store)

        # Every RAM slot refcount must drop back to 0 once saves + spills drain.
        for s in range(store.num_ram_slots):
            assert not store.ram.refed(s), f"RAM slot {s} leaked a refcount"

        # Evicted victim e0 must now be cleanly readable from disk.
        _zero_all(cache)
        rplan = store.lookup_rank0(keys[:1], max_hit_tokens=BLOCK_TOKENS + 1)
        assert rplan["hit_tokens"] == BLOCK_TOKENS
        assert store.restore_rank(
            decoder, 1, rplan, total_tokens=BLOCK_TOKENS + 1, short_capacity=0
        ) == BLOCK_TOKENS
        _assert_snapshots_equal(_row_block_snapshot(cache, 1, 0), originals[0])
        for s in range(store.num_ram_slots):
            assert not store.ram.refed(s), f"RAM slot {s} leaked after restore"
    finally:
        _close_quietly(store)


def test_partial_multimodal_hit_and_checksum_truncation_clamp_image_spans(tmp_path):
    """Both lookup_rank0 and post-checksum restore_rank clamp hits so the
    boundary never lands strictly inside an image span, while valid disk blocks
    truncated only by clamping remain intact on disk."""
    module = _require_store()
    ns = _namespace(b"hy4-pc-mmclamp")
    cache, decoder, store, cache_dir = _make_store(
        module, tmp_path, rows=2, blocks_per_row=4, ram_slots=1, disk_slots=6
    )
    try:
        # Image spans [1900, 2600) across blocks 1 and 2 (boundary at 2048).
        ids = list(range(4 * BLOCK_TOKENS + 1))
        ids[1900:2600] = [IMAGE_TOKEN_ID] * 700
        span = (1900, 2600)
        h = _img_hash(b"image-payload-mmclamp")
        keys = module.compute_block_keys(ns, ids, image_spans=[span], image_hashes=[h])
        gen = torch.Generator(device="cuda").manual_seed(13)
        originals = {b: _fill_row_block(cache, 0, b, gen) for b in range(4)}

        # Save only blocks 0 and 1 (boundary 2048 sits strictly inside [1900, 2600)).
        assert _save_all(store, decoder, keys[:2]) == 2
        plan_partial = store.lookup_rank0(
            keys, max_hit_tokens=len(ids), image_spans=[span]
        )
        assert plan_partial["hit_tokens"] == BLOCK_TOKENS  # clamped from 2048 -> 1024
        # Release pins from plan_partial via restore_rank.
        assert store.restore_rank(
            decoder, 1, plan_partial, total_tokens=len(ids),
            short_capacity=0, image_spans=[span]
        ) == BLOCK_TOKENS

        # Save remaining blocks 2 and 3, then flush RAM so blocks 0..2 are on disk.
        assert _save_run(store, decoder, keys, skip_blocks=2) == 1
        assert _save_run(store, decoder, keys, skip_blocks=3) == 1
        extra = module.compute_block_keys(_namespace(b"hy4-pc-mm-flush"),
                                          list(range(BLOCK_TOKENS + 1)))
        _fill_row_block(cache, 0, 0, gen)
        assert _save_run(store, decoder, extra, skip_blocks=0) == 1

        # Corrupt block 2's disk slot so checksum fails at block 2 (raw hit = 2048),
        # which lands strictly inside [1900, 2600) and must clamp down to 1024.
        with store._lock:
            d1 = store.index[keys[1]].disk_slot
            d2 = store.index[keys[2]].disk_slot
        assert d1 is not None and d2 is not None
        dat = next(iter(_disk_files(cache_dir)))
        stride = store.disk.stride
        with open(dat, "rb+") as fh:
            fh.seek(d2 * stride + 17)
            b0 = fh.read(1)
            fh.seek(d2 * stride + 17)
            fh.write(bytes([b0[0] ^ 0xFF]))

        _zero_all(cache)
        plan_full = store.lookup_rank0(
            keys, max_hit_tokens=len(ids), image_spans=[span]
        )
        assert plan_full["hit_tokens"] == 4 * BLOCK_TOKENS
        restored = store.restore_rank(
            decoder, 1, plan_full, total_tokens=len(ids),
            short_capacity=0, image_spans=[span]
        )
        assert restored == BLOCK_TOKENS
        _assert_snapshots_equal(_row_block_snapshot(cache, 1, 0), originals[0])
        # Block 1 was valid on disk (only clamped away); its disk copy survives.
        with store._lock:
            assert store.index[keys[1]].disk_slot == d1
            assert keys[2] not in store.index
    finally:
        _close_quietly(store)


def test_lru_touch_preserves_mru_block_under_eviction(tmp_path):
    """Touching an older block via lookup moves it to MRU so the unaccessed
    newer block is evicted from RAM before it."""
    module = _require_store()
    ns = _namespace(b"hy4-pc-lru")
    cache, decoder, store, _ = _make_store(
        module, tmp_path, rows=2, blocks_per_row=3, ram_slots=2, disk_slots=6
    )
    try:
        ids = list(range(3 * BLOCK_TOKENS + 1))
        keys = module.compute_block_keys(ns, ids)
        gen = torch.Generator(device="cuda").manual_seed(14)
        for b in range(3):
            _fill_row_block(cache, 0, b, gen)

        assert _save_run(store, decoder, keys[:2], skip_blocks=0) == 2
        # Touch block 0 via lookup + restore so block 0 becomes MRU and block 1 is LRU.
        p0 = store.lookup_rank0(keys[:1], max_hit_tokens=BLOCK_TOKENS + 1)
        assert store.restore_rank(
            decoder, 1, p0, total_tokens=BLOCK_TOKENS + 1, short_capacity=0
        ) == BLOCK_TOKENS

        # Save block 2 into the 2-slot RAM pool: block 1 (LRU) must evict, block 0 stays.
        assert _save_run(store, decoder, keys, skip_blocks=2) == 1
        with store._lock:
            assert store.index[keys[0]].ram_slot is not None, "MRU block 0 was wrongly evicted"
            assert store.index[keys[1]].ram_slot is None, "LRU block 1 should have been evicted"
            assert store.index[keys[2]].ram_slot is not None
    finally:
        _close_quietly(store)


def test_disk_pool_concurrent_read_write_thread_safety(tmp_path):
    """Concurrent writes and reads against NvmeDiskPool must not race on
    buffered fallback or checksum metadata."""
    module = _require_module()
    ns = _namespace(b"hy4-pc-threads")
    slot_bytes = 4096 * 4
    pool = module.NvmeDiskPool(tmp_path, ns, rank=0, block_bytes=slot_bytes, num_slots=16)
    errors = []
    payloads = [bytes([(i * 37 + j) & 0xFF for j in range(slot_bytes)]) for i in range(16)]
    for i in range(8):
        pool.write_slot(i, payloads[i])

    def writer():
        try:
            for i in range(8, 16):
                pool.write_slot(i, payloads[i])
        except Exception as exc:
            errors.append(exc)

    def reader():
        try:
            for _ in range(4):
                for i in range(8):
                    got = pool.read_slot(i)
                    assert got is not None and bytes(got) == payloads[i]
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    pool.close()
    assert not errors, f"concurrent disk pool errors: {errors!r}"


def test_namespace_isolation_and_legacy_mtp_refusal(tmp_path, monkeypatch):
    """Namespace IDs isolate distinct model_dir and HY4_MOE_A4_MIN_ROWS values,
    and legacy MTP (draft without DFly2) forces the cache disabled."""
    module = _require_module()
    d_a = tmp_path / "model-a"
    d_b = tmp_path / "model-b"
    d_a.mkdir()
    d_b.mkdir()
    (d_a / "config.json").write_text('{"hidden_size": 6144}')
    (d_b / "config.json").write_text('{"hidden_size": 6144, "v": 2}')

    common = dict(
        world=WORLD, block_tokens=BLOCK_TOKENS, page_size=64,
        record_layers=RECORD_LAYERS, index_layers=INDEX_OWNERS,
        latent_record_bytes=LATENT_RECORD_BYTES, index_head_dim=INDEX_HEAD_DIM,
        index_dtype=torch.bfloat16,
    )
    ns_a = module.compute_namespace_id(**common, model_dir=str(d_a))
    ns_b = module.compute_namespace_id(**common, model_dir=str(d_b))
    assert ns_a != ns_b

    monkeypatch.setenv("HY4_MOE_A4_MIN_ROWS", "64")
    ns_64 = module.compute_namespace_id(**common, model_dir=str(d_a))
    monkeypatch.setenv("HY4_MOE_A4_MIN_ROWS", "128")
    ns_128 = module.compute_namespace_id(**common, model_dir=str(d_a))
    assert ns_64 != ns_128

    # Legacy MTP (weights.draft present, has_dfly=False) disables the cache.
    if os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available():
        device = torch.device("cuda")
        fake_cache = _FakeHy4Cache(rows=1, blocks_per_row=1, device=device)
        dec = _FakeDecoder(fake_cache)
        dec.weights = SimpleNamespace(draft=object())
        dec.has_dfly = False
        store = module.Hy4PrefixCache(
            rank=0, world=WORLD, block_tokens=BLOCK_TOKENS,
            ram_gb=_ram_gb(1), disk_gb=0.0,
            cache_dir=str(tmp_path / "mtp"), ctx=_fake_ctx(device),
            decoder=dec, dist_group=None, model_dir=str(d_a),
        )
        try:
            assert not store.enabled
            assert store.lookup_rank0([b"\x01" * 32], BLOCK_TOKENS + 1)["hit_tokens"] == 0
        finally:
            _close_quietly(store)


def test_tier1_gpu_reuse_short_kv_reconstruct_and_tier3_restart_persistence(tmp_path):
    """Covers Tier-1 zero-copy/D2D reuse, Case B short-KV reconstruction, and
    Tier-3 reload across flush_and_close -> fresh Hy4PrefixCache instance."""
    module = _require_store()
    cache, decoder, store, cache_dir = _make_store(
        module, tmp_path, rows=2, blocks_per_row=2, ram_slots=1, disk_slots=4
    )
    try:
        # Attach short-KV tables (world=8, short_capacity=2048 -> 2 blocks)
        # with world=1 fake store to verify bit-exact interleave without Gloo.
        ids = list(range(2 * BLOCK_TOKENS + 1))
        keys = store.compute_block_keys(ids)
        gen = torch.Generator(device="cuda").manual_seed(15)
        originals = {b: _fill_row_block(cache, 0, b, gen) for b in range(2)}

        # Tier-1 mark on row 0 -> D2D copy to row 1 -> zero-copy self-reuse on row 0.
        store.mark_tier1(0, keys, 2)
        assert store.peek_tier1_row(keys, len(ids)) == 0
        p_t1 = store.lookup_rank0(keys, max_hit_tokens=len(ids))
        assert p_t1["tier1_src_row"] == 0 and p_t1["hit_tokens"] == 2 * BLOCK_TOKENS
        assert store.restore_rank(
            decoder, 1, p_t1, total_tokens=len(ids), short_capacity=0
        ) == 2 * BLOCK_TOKENS
        for b in range(2):
            _assert_snapshots_equal(_row_block_snapshot(cache, 1, b), originals[b])
        store.drop_tier1(0)
        assert store.peek_tier1_row(keys, len(ids)) is None

        # Persist both blocks to Tier 3, then flush_and_close and reload fresh.
        assert _save_all(store, decoder, keys, row=1) == 2
        store.flush_and_close()

        _zero_all(cache)
        store2 = module.Hy4PrefixCache(
            rank=0, world=WORLD, block_tokens=BLOCK_TOKENS,
            ram_gb=_ram_gb(2), disk_gb=_disk_gb(4),
            cache_dir=str(cache_dir), ctx=_fake_ctx(cache.device),
            decoder=decoder, dist_group=None,
        )
        try:
            p_reload = store2.lookup_rank0(keys, max_hit_tokens=len(ids))
            assert p_reload["hit_tokens"] == 2 * BLOCK_TOKENS
            assert all(s is not None for s in p_reload["disk_slots"])
            assert store2.restore_rank(
                decoder, 0, p_reload, total_tokens=len(ids), short_capacity=0
            ) == 2 * BLOCK_TOKENS
            for b in range(2):
                _assert_snapshots_equal(_row_block_snapshot(cache, 0, b), originals[b])
        finally:
            _close_quietly(store2)

        # Case B short-KV reconstruction on world=1 (verifies pack + interleave).
        dev = cache.device
        scache = _FakeHy4Cache(rows=2, blocks_per_row=2, device=dev)
        scache.world = 1
        scache.local_slots = 2 * BLOCK_TOKENS
        scache.records = {
            layer: torch.zeros(
                -(-2 * scache.local_slots // 64), 64, LATENT_RECORD_BYTES,
                dtype=torch.uint8, device=dev,
            )
            for layer in RECORD_LAYERS
        }
        scache.index = {
            owner: torch.zeros(
                2 * scache.local_slots, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=dev
            )
            for owner in INDEX_OWNERS
        }
        short_cap = 2 * BLOCK_TOKENS
        scache.short = {
            layer: torch.zeros(
                2 * short_cap, LATENT_RECORD_BYTES, dtype=torch.uint8, device=dev
            )
            for layer in RECORD_LAYERS
        }
        scache.short_index = {
            owner: torch.zeros(
                2 * short_cap, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=dev
            )
            for owner in INDEX_OWNERS
        }
        sdec = _FakeDecoder(scache)
        sstore = module.Hy4PrefixCache(
            rank=0, world=1, block_tokens=BLOCK_TOKENS,
            ram_gb=(4 * BLOCK_BYTES * 8 + 1) / 1024**3, disk_gb=0.0,
            cache_dir=str(tmp_path / "short"), ctx=SimpleNamespace(dist=None, device=dev, rank=0, world=1),
            decoder=sdec, dist_group=None,
        )
        try:
            # Fill block 0 on row 0 and reconstruct short KV on row 1 via RAM hit.
            for layer, tbl in scache.records.items():
                tbl.view(-1, LATENT_RECORD_BYTES)[:BLOCK_TOKENS].copy_(
                    torch.randint(0, 256, (BLOCK_TOKENS, LATENT_RECORD_BYTES),
                                  dtype=torch.uint8, device=dev, generator=gen)
                )
            for owner, tbl in scache.index.items():
                tbl.view(torch.uint8).view(-1, INDEX_HEAD_DIM * 2)[:BLOCK_TOKENS].copy_(
                    torch.randint(0, 256, (BLOCK_TOKENS, INDEX_HEAD_DIM * 2),
                                  dtype=torch.uint8, device=dev, generator=gen)
                )
            exp_rec0 = scache.records[0].view(-1, LATENT_RECORD_BYTES)[:BLOCK_TOKENS].clone()
            exp_idx0 = scache.index[0][:BLOCK_TOKENS].clone()
            skeys = sstore.compute_block_keys(list(range(BLOCK_TOKENS + 1)))
            sp = sstore.plan_save_rank0(skeys, 0)
            sstore.save_rank(sdec, 0, sp)
            rp = sstore.lookup_rank0(skeys, BLOCK_TOKENS + 1)
            assert sstore.restore_rank(
                sdec, 1, rp, total_tokens=BLOCK_TOKENS + 1, short_capacity=short_cap
            ) == BLOCK_TOKENS
            assert torch.equal(
                scache.short[0][short_cap:short_cap + BLOCK_TOKENS], exp_rec0
            )
            assert torch.equal(
                scache.short_index[0][short_cap:short_cap + BLOCK_TOKENS].view(torch.uint8),
                exp_idx0.view(torch.uint8),
            )
        finally:
            _close_quietly(sstore)
    finally:
        _close_quietly(store)


def test_disk_write_failure_clears_slot_and_preserves_ram_entry(tmp_path):
    """When a background disk spill fails with OSError, the disk slot is
    forgotten and returned to free_disk while the RAM copy stays valid."""
    module = _require_store()
    cache, decoder, store, _ = _make_store(
        module, tmp_path, rows=1, blocks_per_row=1, ram_slots=2, disk_slots=2
    )
    try:
        ids = list(range(BLOCK_TOKENS + 1))
        keys = store.compute_block_keys(ids)
        gen = torch.Generator(device="cuda").manual_seed(16)
        _fill_row_block(cache, 0, 0, gen)

        def boom(slot, data):
            raise OSError("simulated ENOSPC")

        store.disk.write_slot = boom
        plan = store.plan_save_rank0(keys, 0)
        assert plan["blocks"] == 1 and plan["spill_disk_slots"]
        store.save_rank(decoder, 0, plan)
        _drain(store)

        with store._lock:
            e = store.index[keys[0]]
            assert e.ram_slot is not None
            assert e.disk_slot is None
            assert not e.spilling
            assert len(store.free_disk) == store.num_disk_slots
            assert not store.ram.refed(e.ram_slot)
    finally:
        _close_quietly(store)


def test_multiblock_stage_pack_unpack_is_bit_exact(tmp_path):
    """Packing and unpacking k > 1 contiguous blocks in one staging pass must
    preserve every byte across all 78 record layers and 21 index owners."""
    module = _require_store()
    ns = _namespace(b"hy4-pc-multiblock")
    k_blocks = 4
    cache, decoder, store, _ = _make_store(
        module, tmp_path, rows=2, blocks_per_row=k_blocks,
        ram_slots=k_blocks, disk_slots=k_blocks,
    )
    try:
        ids = list(range(k_blocks * BLOCK_TOKENS + 1))
        keys = module.compute_block_keys(ns, ids)
        gen = torch.Generator(device="cuda").manual_seed(17)
        originals = {b: _fill_row_block(cache, 0, b, gen) for b in range(k_blocks)}

        # Single save_rank call packs all 4 contiguous blocks in one _pack_staging(k=4).
        plan = store.plan_save_rank0(keys, skip_blocks=0)
        assert plan["blocks"] == k_blocks
        assert plan["row_blocks"] == [0, 1, 2, 3]
        store.save_rank(decoder, 0, plan)
        _drain(store)

        _zero_all(cache)
        rplan = store.lookup_rank0(keys, max_hit_tokens=len(ids))
        assert rplan["hit_tokens"] == k_blocks * BLOCK_TOKENS
        assert store.restore_rank(
            decoder, 1, rplan, total_tokens=len(ids), short_capacity=0
        ) == k_blocks * BLOCK_TOKENS
        for b in range(k_blocks):
            _assert_snapshots_equal(_row_block_snapshot(cache, 1, b), originals[b])
    finally:
        _close_quietly(store)
