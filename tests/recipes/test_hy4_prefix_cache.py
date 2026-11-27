# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Hy4 three-tier prefix cache (``ignition.recipes.hy4.prefix_cache``).

These tests pin the correctness contract of the prefix cache described in
``/home/tom/hy4/PLAN-hy4-prefix-cache.md`` sections 2-5.1: chained BLAKE2b block
keys over token ids and image digests, bit-exact pack/unpack through pinned host
RAM and an ``O_DIRECT`` per-rank disk file, per-slot checksum rejection, and
LRU/refcount-bounded tier budgets.

The tests are written against the module's documented public API
(``compute_namespace_id``, ``compute_block_keys``, ``clamp_hit_tokens``,
``Hy4PrefixCache`` with ``lookup_rank0`` / ``restore_rank`` / ``plan_save_rank0`` /
``save_rank`` / ``flush_and_close``; plans are plain dicts with the keys listed in
the plan document). Module discovery order: the merged tree first, then the
sibling implementation worktree at
``/opt/models/.scratch/HY4PC/core/ignition/recipes/hy4/prefix_cache.py`` (read
only). When neither exists, every test skips cleanly.

Contract assumptions disclosed up front:
- ``Hy4PrefixCache.__init__`` accepts fractional GB budgets; per-rank slot counts
  derive from ``ram_gb * 1024**3 // world // block_bytes`` and
  ``disk_gb * 10**9 // world // block_bytes`` (plan sections 4.3-4.4). Budgets
  here are a handful of blocks.
- ``lookup_rank0(block_keys, max_hit_tokens)`` treats ``max_hit_tokens`` as the
  full prompt length: Invariant 1 keeps at least one uncached tail token, so a
  hit of ``k * block_tokens`` requires ``max_hit_tokens >= k * block_tokens + 1``.
- ``plan_save_rank0(block_keys, skip_blocks)`` packs row blocks
  ``skip_blocks .. skip_blocks + plan["blocks"]``, so blocks are saved in
  contiguous runs from the row start; saving past a full RAM tier requires
  draining the write-behind writer between runs.
- ``flush_and_close()`` closes the pools (SIGTERM path), so mid-test drains use
  the writer's ``wait_idle``; the async spill must complete before any Tier-3
  read.
- ``ctx`` is only consulted for distributed collectives; all restores here are
  Case A (``short_capacity=0``), which needs no collective, so a stub context
  suffices.
- Tier-2 pinned RAM and GPU staging require CUDA, so the store tests skip when
  ``CUDA_VISIBLE_DEVICES`` is unset (plan section 6 Phase 1 runs them with
  ``CUDA_VISIBLE_DEVICES=5``). ``tmp_path`` should sit on a filesystem that
  supports ``O_DIRECT``; the disk pool falls back to buffered IO where it does
  not, which still exercises the checksum and budget paths.
"""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

BLOCK_TOKENS = 1024
BLOCK_BYTES = 7_237_632  # 78*128*656 records + 21*128*256 index bytes (plan section 2)
WORLD = 8
LOCAL_SLOTS_PER_BLOCK = BLOCK_TOKENS // WORLD  # 128
RECORD_LAYERS = tuple(range(78))
INDEX_OWNERS = tuple(range(21))
LATENT_RECORD_BYTES = 656
INDEX_HEAD_DIM = 128
IMAGE_TOKEN_ID = 151_655  # any out-of-vocabulary marker; the cache must not special-case it

_SIBLING_CORE_MODULE = Path(
    "/opt/models/.scratch/HY4PC/core/ignition/recipes/hy4/prefix_cache.py"
)

_LOADED = None  # (module | None, load_error | None)


def _load_prefix_cache():
    """Import the prefix cache module, preferring the merged tree.

    Falls back to the sibling implementation worktree (read only) so the test
    stream and the implementation stream can land independently. Returns
    ``(module, None)`` on success or ``(None, reason)`` when unavailable.
    """
    global _LOADED
    if _LOADED is not None:
        return _LOADED
    try:
        from ignition.recipes.hy4 import prefix_cache as module
        _LOADED = (module, None)
        return _LOADED
    except ImportError:
        pass
    if _SIBLING_CORE_MODULE.exists():
        spec = importlib.util.spec_from_file_location(
            "hy4_prefix_cache_under_test", _SIBLING_CORE_MODULE
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            _LOADED = (module, None)
        except Exception as exc:  # sibling module mid-edit or relative-import bound
            sys.modules.pop(spec.name, None)
            _LOADED = (None, f"sibling module failed to import: {exc!r}")
    else:
        _LOADED = (None, "ignition.recipes.hy4.prefix_cache not present in tree or sibling worktree")
    return _LOADED


def _require_module():
    module, reason = _load_prefix_cache()
    if module is None:
        pytest.skip(f"prefix cache module unavailable: {reason}")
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
        self.records = {
            layer: torch.zeros(flat, 64, LATENT_RECORD_BYTES, dtype=torch.uint8, device=device)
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
        payload = torch.randint(0, 256, (n, 64, LATENT_RECORD_BYTES),
                                dtype=torch.uint8, device=table.device, generator=generator)
        table.view(-1, LATENT_RECORD_BYTES)[j0:j0 + n] = payload.view(n * 64, LATENT_RECORD_BYTES)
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
        oldest = store.lookup_rank0(keys[:1], max_hit_tokens=BLOCK_TOKENS + 1)
        assert newest.get("hit_tokens", 0) == BLOCK_TOKENS
        assert any(s is not None for s in newest.get("ram_slots") or []), \
            "newest block should still hold a RAM slot"
        assert oldest.get("hit_tokens", 0) == BLOCK_TOKENS
        assert any(s is not None for s in oldest.get("disk_slots") or []), \
            "oldest block should have spilled to disk"
        assert all(s is None for s in oldest.get("ram_slots") or []) or \
            any(s is not None for s in oldest.get("promote_ram_slots") or []), \
            "a freshly promoted slot must be marked in promote_ram_slots"

        # Refcount safety: hold the oldest block's plan (its promoted RAM slot
        # carries a live reader's refcount), apply eviction pressure with four
        # more saves, then restore through the held plan. The referenced
        # bytes must survive intact — a slot with a live reference is never
        # recycled to a new block.
        held = store.lookup_rank0(keys[:1], max_hit_tokens=BLOCK_TOKENS + 1)
        assert held.get("hit_tokens", 0) == BLOCK_TOKENS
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
