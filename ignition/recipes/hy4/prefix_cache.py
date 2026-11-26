# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Three-tier prefix cache for the Hy4 TP8+CP8 serving stack.

Reuses committed KV across requests that share a prompt prefix. Storage is
keyed by chained BLAKE2b-256 block keys over ``BLOCK_TOKENS``-token windows
of the request's token ids plus per-image content digests, so two requests
share blocks exactly up to their first differing token or image. Three tiers,
per rank:

* Tier 1 — warm idle GPU rows: committed rows the serve layer keeps after
  completion; a match copies on-device (or reuses the row) instead of any
  host transfer. Rank 0 tracks which row holds which blocks.
* Tier 2 — pinned host RAM: fixed slabs of ``SLAB_BLOCKS`` blocks each,
  faulted at startup so NUMA placement is decided at boot, never mid-request.
* Tier 3 — NVMe: one preallocated flat file ``r{rank}.dat`` per rank under
  ``<cache_dir>/<ns_hex16>/``, written with ``O_DIRECT`` where the filesystem
  supports it, with a BLAKE2b-64 checksum per slot and an atomically
  replaced per-rank JSON manifest. A checksum mismatch is a cache miss: the
  entry is dropped on every rank and the tokens recompute.

Correctness invariants this module enforces (the serve layer enforces the
rest; see ``PLAN-hy4-prefix-cache.md`` sections 2-5):

1. A restore never covers the final prompt token: ``lookup_rank0`` clamps
   ``hit_tokens`` to a multiple of ``BLOCK_TOKENS`` that leaves at least one
   uncached tail token, so final-token logits, the DFly2 ``last_hidden``, and
   ``dfly_state`` always come from a real forward.
2. Replicated short-KV tables (``cache.short`` / ``cache.short_index``,
   positions below ``short_capacity``) are reconstructed after any restore
   with ``hit_tokens < short_capacity`` or ``total_tokens <= short_capacity``
   via a Gloo ``all_gather`` over pinned host bytes — never NCCL, because the
   serve process group is CPU/Gloo.
3. Image token spans are never split at the hit boundary and image content
   enters the block key, so equal-resolution different images never collide.
4. A namespace fingerprint (checkpoint digest + cache geometry + prefill
   numerical-mode env) prefixes every key chain and names the disk
   directory, so blocks from a different build are never read.
5. Rank 0 owns the index, LRU order, and slot allocation; every plan is a
   plain Gloo-broadcastable dict so all ranks touch identical slot ids in
   lockstep. No sync, host copy, or blocking IO happens inside an
   ``overlapped()`` lane — the entry points raise if called there.
6. Only complete committed blocks are saved; restore writes in place into
   the existing cache tensors (``DecodeGraphs`` pins their addresses) and
   never reallocates.

The module imports without CUDA: device objects are created lazily on first
GPU use, so CPU unit tests exercise hashing, clamping, the RAM pool, the
disk store, and eviction without a device.
"""

import hashlib
import json
import os
import queue
import struct
import threading
from array import array
from collections import OrderedDict, deque

import torch

# --- format constants -------------------------------------------------------

#: Domain tag for the namespace fingerprint (Invariant 4). Change when the
#: fingerprint field set changes so old directories are never read.
FORMAT_VERSION = b"hy4-pc-v1"

#: Domain tag for the per-block chained key (Invariant 3.4).
BLOCK_DOMAIN = b"hy4-pc-block-v1"

#: Global tokens per cached block. Divides the chunk (2048), overlapped pair
#: (4096), short capacity (8192), and local need (8192) granularities; at
#: world 8 a block is 128 local slots, a multiple of the 64-slot page.
BLOCK_TOKENS = 1024

#: O_DIRECT alignment for disk slots.
PAGE_ALIGN = 4096

#: Blocks per Tier-2 slab (bounds the startup fault cost and the pin unit).
SLAB_BLOCKS = 32

#: Blocks per GPU staging pass (one large pinned<->device DMA each way).
STAGE_BLOCKS = 8

#: Fallback for the fused record size when the cache tensors are absent
#: (``ignition/recipes/hy4/config.LATENT_RECORD_BYTES``).
DEFAULT_LATENT_RECORD_BYTES = 656

#: Fallback index-key head dim (``index_head_dim`` of the served config).
DEFAULT_INDEX_HEAD_DIM = 128

_MODEL_DIR_DEFAULT = "/model"


# --- hashing helpers --------------------------------------------------------

def _feed(h, obj):
    """Feed one value into a digest with unambiguous framing.

    Length prefixes and type tags keep the encoding injective: no tuple of
    fields can collide with a differently structured one.
    """
    if obj is None:
        h.update(b"\x00")
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        b = bytes(obj)
        h.update(b"\x01" + struct.pack("<I", len(b)) + b)
    elif isinstance(obj, str):
        e = obj.encode("utf-8")
        h.update(b"\x02" + struct.pack("<I", len(e)) + e)
    elif isinstance(obj, bool):
        h.update(b"\x03\x01" if obj else b"\x03\x00")
    elif isinstance(obj, int):
        h.update(b"\x04" + struct.pack("<q", obj))
    elif isinstance(obj, (list, tuple)):
        h.update(b"\x05" + struct.pack("<I", len(obj)))
        for item in obj:
            _feed(h, item)
    else:
        raise TypeError(f"unhashable namespace field: {type(obj).__name__}")


def file_sha256(path):
    """SHA-256 of a file's bytes, or None when the file does not exist."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.digest()
    except OSError:
        return None


def checkpoint_digest(model_dir=_MODEL_DIR_DEFAULT):
    """Checkpoint identity: SHA-256 of ``export_report.json``.

    Falls back to the joint digest of ``model.safetensors.index.json`` and
    ``config.json`` when the export report is absent, so a checkpoint without
    a report still gets a content-derived namespace.
    """
    dig = file_sha256(os.path.join(model_dir, "export_report.json"))
    if dig is not None:
        return dig
    h = hashlib.sha256()
    found = False
    for name in ("model.safetensors.index.json", "config.json"):
        d = file_sha256(os.path.join(model_dir, name))
        if d is not None:
            h.update(d)
            found = True
    return h.digest() if found else b"no-checkpoint-digest"


def a4_sidecar_digest(a4_dir):
    """Digest of the A4 prefill sidecar directory, or the string ``none``.

    The A4 sidecar (``HY4_MOE_A4``: ``r0.pt .. r7.pt``) changes prefill
    numerics, so its content belongs in the namespace fingerprint.
    """
    if not a4_dir or not os.path.isdir(a4_dir):
        return "none"
    h = hashlib.sha256()
    found = False
    for name in sorted(os.listdir(a4_dir)):
        if name.endswith(".pt"):
            d = file_sha256(os.path.join(a4_dir, name))
            if d is not None:
                h.update(name.encode("utf-8"))
                h.update(d)
                found = True
    return h.hexdigest() if found else "none"


def compute_namespace_id(*, world, block_tokens, page_size, record_layers,
                         index_layers, latent_record_bytes, index_head_dim,
                         index_dtype, model_dir=_MODEL_DIR_DEFAULT,
                         a4_dir=None, env=None):
    """32-byte namespace fingerprint over the cache's identity fields.

    Covers the format version, the checkpoint digest, the parallelism and
    cache-layout parameters, and the prefill numerical-mode environment
    (``HY4_MOE_A4`` sidecar, ``B12X_W4A16_A4_PREFILL_TERMS``, ``HY4_WIRE``,
    ``B12X_PCIE_DMA_FP8``). Two serves share disk blocks only when every one
    of these matches, which is what keeps a rebuilt or re-quantized engine
    from reading stale KV.
    """
    env = os.environ if env is None else env
    h = hashlib.blake2b(digest_size=32)
    _feed(h, FORMAT_VERSION)
    _feed(h, checkpoint_digest(model_dir))
    _feed(h, int(world))
    _feed(h, int(block_tokens))
    _feed(h, int(page_size))
    _feed(h, [int(x) for x in record_layers])
    _feed(h, [int(x) for x in index_layers])
    _feed(h, int(latent_record_bytes))
    _feed(h, int(index_head_dim))
    _feed(h, str(index_dtype))
    _feed(h, a4_sidecar_digest(a4_dir if a4_dir is not None
                              else (env.get("HY4_MOE_A4") or None)))
    _feed(h, env.get("B12X_W4A16_A4_PREFILL_TERMS", "none"))
    _feed(h, env.get("HY4_WIRE", "bf16"))
    _feed(h, env.get("B12X_PCIE_DMA_FP8", "none"))
    return h.digest()


def _normalize_images(image_spans, image_hashes):
    """Zip spans and digests into ``(start, end, grid_thw, img_hash)`` tuples.

    ``image_spans`` entries are ``(start, end)`` or ``(start, end,
    grid_thw)`` over global token positions of one image's placeholder run;
    ``image_hashes`` holds the BLAKE2b digest of each image's preprocessed
    u8 bytes, positionally parallel to the spans.
    """
    out = []
    spans = list(image_spans or ())
    hashes = list(image_hashes or ())
    for i, span in enumerate(spans):
        span = tuple(span)
        start, end = int(span[0]), int(span[1])
        grid = span[2] if len(span) > 2 else None
        if grid is not None:
            grid = tuple(int(x) for x in grid)
        dig = hashes[i] if i < len(hashes) else None
        out.append((start, end, grid, dig))
    return out


def compute_block_keys(namespace_id, ids, image_spans=(), image_hashes=(),
                       block_tokens=BLOCK_TOKENS):
    """Chained BLAKE2b-256 content keys for the complete blocks of ``ids``.

    Block ``k`` covers ``ids[k*B : (k+1)*B]`` and its key chains from block
    ``k-1``'s key (block 0 chains from ``namespace_id``), so the key list is
    a prefix code: two requests share keys exactly up to their first
    differing token, and a changed token, image digest, or namespace
    invalidates every downstream block. Only complete ``block_tokens``
    blocks are keyed; a partial tail block never appears. Each block folds
    the token ids as ``array('q')`` bytes and, for every image overlapping
    the window, the window-relative span plus the image's grid and content
    digest, so equal ``image_token_id`` runs of different images cannot
    collide.
    """
    n = len(ids)
    complete = n // block_tokens
    images = _normalize_images(image_spans, image_hashes)
    keys = []
    parent = bytes(namespace_id)
    for k in range(complete):
        b_start = k * block_tokens
        b_end = b_start + block_tokens
        h = hashlib.blake2b(digest_size=32)
        h.update(BLOCK_DOMAIN)
        h.update(parent)
        h.update(array("q", (int(t) for t in ids[b_start:b_end])).tobytes())
        overlaps = [(max(s, b_start) - b_start, min(e, b_end) - b_start, g, d)
                    for (s, e, g, d) in images if s < b_end and e > b_start]
        h.update(struct.pack("<H", len(overlaps)))
        for (rel0, rel1, grid, dig) in overlaps:
            h.update(struct.pack("<II", rel0, rel1))
            if grid is None:
                h.update(b"\x00")
            else:
                h.update(b"\x01" + struct.pack("<III", *grid))
            if dig is None:
                h.update(b"\x00")
            else:
                d = bytes(dig)
                h.update(b"\x01" + struct.pack("<I", len(d)) + d)
        parent = h.digest()
        keys.append(parent)
    return keys


def clamp_hit_tokens(matched_block_tokens, total_tokens, image_spans=(),
                     block_tokens=BLOCK_TOKENS):
    """Clamp a block-match length per Invariants 1 and 3.3.

    The result is a multiple of ``block_tokens`` that leaves at least one
    uncached tail token, and never falls strictly inside an image span: a
    boundary inside an image rounds down to that image's block-aligned
    start, so a cached prefix either holds a whole image or none of it.
    """
    hit = min(int(matched_block_tokens), int(total_tokens) - 1)
    hit = (hit // block_tokens) * block_tokens
    for (start, end, _grid, _dig) in _normalize_images(image_spans, ()):
        if start < hit < end:
            hit = (start // block_tokens) * block_tokens
    return max(hit, 0)


def _assert_not_overlapped(what):
    """Refuse host copies / blocking IO inside an overlapped lane.

    ``HY4_OVERLAP_SYNC_GUARD`` raises on any sync inside ``forward_overlapped``;
    calling a cache entry point there would corrupt the overlapped schedule,
    so the entry points fail fast instead.
    """
    try:
        from .lanes import overlapped
    except ImportError:
        try:
            from lanes import overlapped  # standalone import (sys.path form)
        except ImportError:
            return
    if overlapped():
        raise RuntimeError(f"prefix_cache.{what} must run outside forward_overlapped")


def _pinned_empty(*shape):
    """A uint8 host tensor, pinned when CUDA is available to pin."""
    try:
        return torch.empty(*shape, dtype=torch.uint8, pin_memory=True)
    except (RuntimeError, NotImplementedError):
        return torch.empty(*shape, dtype=torch.uint8)


# --- Tier 2: pinned host RAM slab pool ---------------------------------------

class HostRamPool:
    """Pinned host RAM slot pool allocated in fixed slabs.

    Slabs (not one monolithic allocation) keep the startup fault cost
    bounded and fail fast at boot when the NUMA node lacks free memory:
    ``zero_()`` touches every page the moment the pool is built. Slot ``i``
    lives in slab ``i // SLAB_BLOCKS`` at row ``i % SLAB_BLOCKS``. The pool
    tracks in-flight refcounts (restore reads, disk-writer drains); the
    rank-0 allocator in :class:`Hy4PrefixCache` owns which slots are held by
    which block, so a slot being read or drained is never handed out.
    """

    def __init__(self, block_bytes, num_slots, *, slab_blocks=SLAB_BLOCKS,
                 pin=True):
        self.block_bytes = int(block_bytes)
        self.num_slots = int(num_slots)
        self.slab_blocks = int(slab_blocks)
        self.refcount = [0] * self.num_slots
        self.slabs = []
        self.pinned = False
        left = self.num_slots
        while left > 0:
            n = min(self.slab_blocks, left)
            slab = None
            if pin:
                try:
                    slab = torch.empty(n, self.block_bytes, dtype=torch.uint8,
                                       pin_memory=True)
                    self.pinned = True
                except (RuntimeError, NotImplementedError):
                    slab = None
            if slab is None:
                slab = torch.empty(n, self.block_bytes, dtype=torch.uint8)
            slab.zero_()  # fault every page in now, never mid-request
            self.slabs.append(slab)
            left -= n

    def ref(self, slot):
        self.refcount[slot] += 1

    def unref(self, slot):
        self.refcount[slot] -= 1
        return self.refcount[slot]

    def refed(self, slot):
        return self.refcount[slot] > 0

    def slot_view(self, slot):
        """The slot's ``(block_bytes,)`` uint8 tensor (pinned when pinned)."""
        return self.slabs[slot // self.slab_blocks][slot % self.slab_blocks]

    def close(self):
        self.slabs.clear()


# --- Tier 3: per-rank flat NVMe slot store -----------------------------------

class NvmeDiskPool:
    """Per-rank preallocated flat slot file with checksums and a manifest.

    One file ``r{rank}.dat`` indexed by ``slot * stride`` avoids inode bloat
    and keeps every slot 4 KiB aligned (the block payload is an exact
    multiple of the page size), which lets writes and reads use ``O_DIRECT``
    through page-aligned staging buffers and bypass the page cache entirely.
    Where the filesystem rejects ``O_DIRECT`` (tmpfs in tests, for example)
    the pool transparently falls back to buffered IO. Every slot carries a
    BLAKE2b-64 checksum; a read that fails the check returns None so the
    caller treats the block as a miss and recomputes — corrupted KV is never
    served.
    """

    def __init__(self, cache_dir, namespace_id, rank, block_bytes, num_slots,
                 *, allow_direct=True):
        self.block_bytes = int(block_bytes)
        self.stride = ((self.block_bytes + PAGE_ALIGN - 1)
                       // PAGE_ALIGN) * PAGE_ALIGN
        self.num_slots = int(num_slots)
        self.rank = int(rank)
        self.namespace_id = bytes(namespace_id)
        self.dir = os.path.join(cache_dir, self.namespace_id[:8].hex())
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, f"r{self.rank}.dat")
        self.checksums = {}          # slot -> 8-byte digest
        self._lock = threading.Lock()
        self._align_buf = None       # page-aligned O_DIRECT staging buffer
        self._align_buf_len = 0
        self._direct = False
        self._fd = None
        flags = os.O_RDWR | os.O_CREAT
        if allow_direct and hasattr(os, "O_DIRECT"):
            try:
                self._fd = os.open(self.path, flags | os.O_DIRECT, 0o644)
                self._direct = True
            except OSError:
                self._fd = None
        if self._fd is None:
            self._fd = os.open(self.path, flags, 0o644)
        self._preallocate()

    # -- low-level aligned IO -------------------------------------------------

    def _preallocate(self):
        want = self.num_slots * self.stride
        try:
            os.posix_fallocate(self._fd, 0, want)
            return
        except (AttributeError, OSError):
            pass
        try:
            os.truncate(self.path, max(want, os.path.getsize(self.path)))
        except OSError:
            pass

    def _aligned(self, size):
        import mmap
        if self._align_buf is None or self._align_buf_len < size:
            if self._align_buf is not None:
                self._align_buf.close()
            self._align_buf = mmap.mmap(-1, size)  # page-aligned anonymous
            self._align_buf_len = size
        return self._align_buf

    def _go_buffered(self):
        if self._direct:
            self._direct = False
            os.close(self._fd)
            self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)

    def _write_raw(self, slot, payload):
        off = slot * self.stride
        if self._direct:
            buf = self._aligned(self.stride)
            buf[:self.block_bytes] = payload
            if self.stride != self.block_bytes:
                buf[self.block_bytes:self.stride] = b"\x00" * (
                    self.stride - self.block_bytes)
            try:
                os.pwrite(self._fd, buf, off)
                return
            except OSError:
                self._go_buffered()
        os.pwrite(self._fd, bytes(payload), off)

    def _read_raw(self, slot, n):
        off = slot * self.stride
        if self._direct:
            buf = self._aligned(self.stride)
            try:
                got = 0
                while got < self.stride:
                    r = os.preadv(self._fd, [memoryview(buf)[got:self.stride]],
                                  off + got)
                    if r <= 0:
                        break
                    got += r
                if got == self.stride:
                    return bytes(buf[:n])
            except OSError:
                pass
            self._go_buffered()
        return os.pread(self._fd, n, off)

    # -- checked slot API -----------------------------------------------------

    def write_slot(self, slot, payload):
        """Write one block payload; returns its 8-byte BLAKE2b checksum."""
        payload = bytes(payload)
        if len(payload) != self.block_bytes:
            raise ValueError(f"payload {len(payload)} != block_bytes "
                             f"{self.block_bytes}")
        checksum = hashlib.blake2b(payload, digest_size=8).digest()
        self._write_raw(slot, payload)
        with self._lock:
            self.checksums[slot] = checksum
        return checksum

    def read_slot(self, slot):
        """Read one block payload, or None when absent or checksum-mismatched.

        A mismatch is treated as a cache miss (never serve corrupted KV);
        the slot's checksum entry is dropped so it stops being referenced.
        """
        with self._lock:
            want = self.checksums.get(slot)
        if want is None:
            return None
        raw = self._read_raw(slot, self.block_bytes)
        if raw is None or len(raw) != self.block_bytes:
            return None
        if hashlib.blake2b(raw, digest_size=8).digest() != want:
            with self._lock:
                self.checksums.pop(slot, None)
            return None
        return raw

    def forget(self, slot):
        with self._lock:
            self.checksums.pop(slot, None)

    # -- manifest ---------------------------------------------------------------

    def save_manifest(self, entries):
        """Atomically persist the rank's slot manifest (write/fsync/replace).

        ``entries`` maps block-key hex to its disk slot; the namespace
        digest rides in the header so a reader can reject foreign trees.
        """
        doc = {"version": 1,
               "namespace": self.namespace_id.hex(),
               "rank": self.rank,
               "block_bytes": self.block_bytes,
               "stride": self.stride,
               "slots": {str(s): c.hex() for s, c in self.checksums.items()},
               "blocks": {k: int(v) for k, v in entries.items()}}
        tmp = os.path.join(self.dir, f"index-r{self.rank}.json.tmp")
        final = os.path.join(self.dir, f"index-r{self.rank}.json")
        with open(tmp, "wb") as fh:
            fh.write(json.dumps(doc, separators=(",", ":")).encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)

    def load_manifest(self):
        """Load this rank's manifest, or None when absent or foreign."""
        final = os.path.join(self.dir, f"index-r{self.rank}.json")
        try:
            with open(final, "rb") as fh:
                doc = json.loads(fh.read())
        except (OSError, ValueError):
            return None
        if (doc.get("namespace") != self.namespace_id.hex()
                or doc.get("block_bytes") != self.block_bytes
                or doc.get("stride") != self.stride):
            return None
        self.checksums = {int(s): bytes.fromhex(c)
                          for s, c in doc.get("slots", {}).items()}
        return {k: int(v) for k, v in doc.get("blocks", {}).items()}

    def close(self):
        try:
            os.close(self._fd)
        except OSError:
            pass
        if self._align_buf is not None:
            self._align_buf.close()
            self._align_buf = None


# --- background write-behind spill --------------------------------------------

class _DiskWriter(threading.Thread):
    """Low-priority Tier-2 -> Tier-3 mirror thread (one per rank).

    Holds a refcount on the source RAM slot for the whole write, so the
    eviction path never recycles a slot whose bytes are still in flight, and
    waits on the pack event so it never reads a slot before its D2H copy
    completed. Eager mirroring keeps RAM eviction O(1): a victim block is
    already on disk when the LRU policy asks. ``on_done`` runs after the
    slot is released (rank 0 returns it to its free list there).
    """

    def __init__(self, ram_pool, disk_pool):
        super().__init__(daemon=True, name="hy4-pc-disk-writer")
        self.ram = ram_pool
        self.disk = disk_pool
        self.q = queue.Queue()
        self._outstanding = 0
        self._outstanding_cv = threading.Condition()

    def enqueue(self, ram_slot, disk_slot, block_key, event=None,
                on_done=None):
        self.ram.ref(ram_slot)
        with self._outstanding_cv:
            self._outstanding += 1
        self.q.put((ram_slot, disk_slot, block_key, event, on_done))

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                break
            ram_slot, disk_slot, _key, event, on_done = item
            try:
                if event is not None:
                    event.synchronize()
                view = self.ram.slot_view(ram_slot)
                self.disk.write_slot(disk_slot, view.numpy().tobytes())
            except Exception:
                pass  # a failed spill leaves the block RAM-only; never fatal
            finally:
                self.ram.unref(ram_slot)
                if on_done is not None:
                    try:
                        on_done()
                    except Exception:
                        pass
                with self._outstanding_cv:
                    self._outstanding -= 1
                    self._outstanding_cv.notify_all()
                self.q.task_done()

    def wait_idle(self, timeout=None):
        with self._outstanding_cv:
            return self._outstanding_cv.wait_for(
                lambda: self._outstanding == 0, timeout=timeout)

    def drain(self, timeout=None):
        self.q.put(None)
        self.join(timeout=timeout)


# --- the cache -----------------------------------------------------------------

class _Entry:
    """One cached block: which tiers hold it and its LRU/ref state."""

    __slots__ = ("ram_slot", "disk_slot", "tier1_row", "pinned",
                 "last_used", "spilling")

    def __init__(self):
        self.ram_slot = None
        self.disk_slot = None
        self.tier1_row = None
        self.pinned = False
        self.last_used = 0
        self.spilling = False


class Hy4PrefixCache:
    """Rank-local executor of a rank-0-authoritative three-tier prefix cache.

    Rank 0 alone owns the block index, LRU order, and the Tier-2/Tier-3 slot
    allocators; ``lookup_rank0`` and ``plan_save_rank0`` return plain dicts
    (Gloo-broadcastable) that the serve layer broadcasts, then every rank
    runs ``restore_rank`` / ``save_rank`` on the same slot ids in lockstep.
    Plans are dicts of ints, lists, and hex strings only.

    ``ctx`` is the serve context (``ctx.dist`` is the Gloo process group,
    used for the short-KV gather — never NCCL, which cannot see its CPU
    tensors). ``decoder.cache`` supplies the storage geometry, discovered
    from ``sorted(cache.records)`` / ``sorted(cache.index)`` rather than
    hardcoded, so the block payload tracks the real table families.

    RestorePlan (from ``lookup_rank0``): ``hit_tokens``, ``tier1_src_row``,
    ``ram_slots`` (per block, RAM slot or None), ``disk_slots`` (per block,
    disk slot or None), ``promote_ram_slots`` (per block: RAM slot freshly
    allocated for a disk hit), ``evict_ops`` (list of
    ``{ram_slot, disk_slot, block_key}`` spill decisions every rank must
    enqueue), ``short_hit`` and ``skip_image_indices`` (recomputed by the
    restore / serve layer from request state).
    SavePlan (from ``plan_save_rank0``): ``blocks``, ``block_start``,
    ``ram_slots``, ``disk_spill`` (RAM slots to mirror), ``spill_disk_slots``
    (their targets), ``block_keys`` (hex, parallel to ``ram_slots``).
    """

    def __init__(self, *, rank, world, block_tokens, ram_gb, disk_gb,
                 cache_dir, ctx, decoder, dist_group=None):
        self.rank = int(rank)
        self.world = int(world)
        self.block_tokens = int(block_tokens)
        self.ctx = ctx
        self.decoder = decoder
        self.dist = dist_group if dist_group is not None else \
            getattr(ctx, "dist", None)
        cache = getattr(decoder, "cache", None) or getattr(ctx, "cache", None)
        self.cache = cache

        # Geometry discovery (plan section 2): dynamic, never hardcoded.
        if cache is not None and getattr(cache, "records", None):
            self.record_layers = sorted(int(k) for k in cache.records)
            self.index_layers = sorted(int(k) for k in cache.index)
            rec0 = cache.records[self.record_layers[0]]
            self.latent_record_bytes = int(rec0.shape[-1])
            idx0 = cache.index[self.index_layers[0]]
            self.index_head_dim = int(idx0.shape[1])
            self.index_dtype = idx0.dtype
            self.page_size = int(getattr(cache, "page_size", 64))
            geometry_ok = True
        else:
            self.record_layers = []
            self.index_layers = []
            self.latent_record_bytes = DEFAULT_LATENT_RECORD_BYTES
            self.index_head_dim = DEFAULT_INDEX_HEAD_DIM
            self.index_dtype = torch.bfloat16
            self.page_size = 64
            geometry_ok = False

        if self.world < 1 or self.block_tokens % self.world:
            raise ValueError(
                f"block_tokens {self.block_tokens} must be a multiple of the "
                f"CP world {self.world} (a block spans whole interleave rounds)")
        self.local_slots_per_block = self.block_tokens // self.world
        self.block_bytes = self.local_slots_per_block * (
            len(self.record_layers) * self.latent_record_bytes
            + len(self.index_layers) * self.index_head_dim
            * self.index_dtype.itemsize)
        self.disk_stride = ((self.block_bytes + PAGE_ALIGN - 1)
                            // PAGE_ALIGN) * PAGE_ALIGN

        self.ram_gb = float(ram_gb)
        self.disk_gb = float(disk_gb)
        self.cache_dir = cache_dir
        # Fused-record caches only: the eager BF16 latent path has no stable
        # serialized form, and legacy MTP absorb without DFly2 would need a
        # draft KV layer this module does not key. Both run with the cache
        # off — restore is refused, every request recomputes normally.
        self.enabled = bool(
            geometry_ok and (self.ram_gb > 0 or self.disk_gb > 0)
            and not getattr(decoder, "need_absorb", False))

        self.namespace_id = compute_namespace_id(
            world=self.world, block_tokens=self.block_tokens,
            page_size=self.page_size, record_layers=self.record_layers,
            index_layers=self.index_layers,
            latent_record_bytes=self.latent_record_bytes,
            index_head_dim=self.index_head_dim, index_dtype=self.index_dtype,
            a4_dir=os.environ.get("HY4_MOE_A4") or None) \
            if geometry_ok else b"\x00" * 32

        # Tier 2 (per-rank budget: total GiB split over the CP ranks).
        ram_bytes_rank = int(self.ram_gb * 1024 ** 3) // self.world
        self.num_ram_slots = (ram_bytes_rank // self.block_bytes
                              if self.block_bytes else 0)
        self.ram = (HostRamPool(self.block_bytes, self.num_ram_slots)
                    if self.num_ram_slots else None)

        # Tier 3 (decimal GB, matching the on-disk quota the plan budgets).
        disk_bytes_rank = int(self.disk_gb * 10 ** 9) // self.world
        self.num_disk_slots = (disk_bytes_rank // self.block_bytes
                               if self.block_bytes else 0)
        self.disk = (NvmeDiskPool(cache_dir, self.namespace_id, self.rank,
                                  self.block_bytes, self.num_disk_slots)
                     if self.num_disk_slots else None)

        # Rank-0 authoritative index (LRU by touch counter).
        self.index = OrderedDict()          # block_key(bytes) -> _Entry
        self._clock = 0
        self._lock = threading.RLock()
        self.free_ram = deque()
        self.free_disk = deque()
        self._held_ram = set()              # slots owned by some entry
        self._writer = None
        self._disk_manifest_seed = {}
        if self.disk is not None:
            # Every rank restores its own slot checksums from its manifest
            # (reads verify against them); rank 0 additionally seeds the
            # block index so warm prefixes survive a container restart.
            self._disk_manifest_seed = self.disk.load_manifest() or {}
        if self.rank == 0 and self.ram is not None:
            self.free_ram = deque(range(self.num_ram_slots))
        if self.rank == 0 and self.disk is not None:
            self.free_disk = deque(range(self.num_disk_slots))
            for khex, slot in self._disk_manifest_seed.items():
                if slot in self.free_disk:
                    self.free_disk.remove(slot)
                entry = _Entry()
                entry.disk_slot = slot
                self.index[bytes.fromhex(khex)] = entry
        if self.ram is not None and self.disk is not None:
            self._writer = _DiskWriter(self.ram, self.disk)
            self._writer.start()

        # GPU staging (lazy: allocated on first pack/unpack so import and
        # construction never touch a device).
        self._stage = None
        self._copy_stream = None

        self.hits = 0
        self.misses = 0
        self.tokens_restored = 0
        self.tokens_saved = 0
        self._closed = False

    # -- keys -------------------------------------------------------------------

    def compute_namespace_id(self):
        """The 32-byte namespace fingerprint for this cache's geometry."""
        return self.namespace_id

    def compute_block_keys(self, ids, image_spans=(), image_hashes=()):
        """Chained block keys for the complete blocks of ``ids``."""
        return compute_block_keys(self.namespace_id, ids, image_spans,
                                  image_hashes, self.block_tokens)

    # -- rank-0 index bookkeeping -------------------------------------------------

    def _touch(self, entry):
        self._clock += 1
        entry.last_used = self._clock

    def _entry(self, block_key):
        return self.index.get(bytes(block_key))

    def _release_ram(self, slot):
        """Return an unheld, unbusy RAM slot to the rank-0 free list."""
        if self.rank != 0 or self.ram is None or slot is None:
            return
        if slot not in self._held_ram and not self.ram.refed(slot):
            self.free_ram.append(slot)

    def _free_entry_ram(self, entry):
        """Detach an entry's RAM slot (spill or discard decides the rest)."""
        slot = entry.ram_slot
        entry.ram_slot = None
        if slot is not None:
            self._held_ram.discard(slot)
            if not self.ram.refed(slot):
                self.free_ram.append(slot)

    def _drop_entry(self, key):
        """Remove an entry and release its tier slots (a corrupt disk slot
        is forgotten but stays reusable — its bytes are simply overwritten)."""
        entry = self.index.pop(bytes(key), None)
        if entry is None:
            return
        if entry.ram_slot is not None and self.ram is not None:
            self._free_entry_ram(entry)
        if entry.disk_slot is not None and self.disk is not None:
            self.disk.forget(entry.disk_slot)
            self.free_disk.append(entry.disk_slot)

    def _record_evict(self, evict_ops, key, entry, ram_slot):
        """Plan a victim's Tier-3 spill (all ranks mirror it from the plan)."""
        entry.spilling = True
        evict_ops.append({"ram_slot": int(ram_slot),
                          "disk_slot": int(entry.disk_slot),
                          "block_key": bytes(key).hex()})

    def _alloc_ram_slot(self, evict_ops):
        """Rank-0 RAM allocator: free slot, else evict the LRU unpinned one.

        An evicted block not yet on Tier 3 gets a disk slot and a
        write-behind spill recorded in ``evict_ops`` (every rank drains its
        own bytes for the same slot ids). The victim's RAM slot is pinned
        immediately and returns to the free list only when the spill
        completes — the writer holds the refcount meanwhile — so the bytes
        are never overwritten before they reach disk and the allocator never
        hands the in-flight slot to the caller of this plan.
        """
        if self.ram is None:
            return None
        if self.free_ram:
            return self.free_ram.popleft()
        for key, entry in list(self.index.items()):  # oldest first
            if entry.ram_slot is None or entry.pinned or entry.spilling:
                continue
            ram_slot = entry.ram_slot
            entry.ram_slot = None
            self._held_ram.discard(ram_slot)
            was_on_disk = entry.disk_slot is not None
            if self.disk is not None and not was_on_disk:
                entry.disk_slot = self._alloc_disk_slot()
                if entry.disk_slot is not None:
                    # Pin now; the writer unpins and frees after the spill.
                    self.ram.ref(ram_slot)
                    self._record_evict(evict_ops, key, entry, ram_slot)
                    if self.free_ram:
                        return self.free_ram.popleft()
                    continue
            if entry.disk_slot is None:
                self.index.pop(key, None)  # lost from every tier
            if not self.ram.refed(ram_slot):
                self.free_ram.append(ram_slot)  # bytes already on disk
            if self.free_ram:
                return self.free_ram.popleft()
        return None

    def _alloc_disk_slot(self):
        """Rank-0 disk allocator: free slot, else evict an LRU disk copy."""
        if self.disk is None:
            return None
        if self.free_disk:
            return self.free_disk.popleft()
        for key, victim in list(self.index.items()):  # LRU disk eviction
            if victim.disk_slot is None or victim.pinned or victim.spilling:
                continue
            slot = victim.disk_slot
            victim.disk_slot = None
            self.disk.forget(slot)
            if victim.ram_slot is None and victim.tier1_row is None:
                self.index.pop(key, None)
            return slot
        return None

    def _enqueue_evicts(self, plan):
        """Every rank drains its own bytes for the plan's eviction spills."""
        if self._writer is None:
            return
        for op in plan.get("evict_ops") or ():
            slot = int(op["ram_slot"])
            key_hex = op["block_key"]

            def on_done(s=slot, k=key_hex):
                if self.rank == 0:
                    with self._lock:
                        entry = self.index.get(bytes.fromhex(k))
                        if entry is not None:
                            entry.spilling = False
                    self._release_ram(s)

            self._writer.enqueue(slot, int(op["disk_slot"]),
                                 bytes.fromhex(key_hex), on_done=on_done)

    # -- lookup / plans -----------------------------------------------------------

    def _empty_plan(self):
        return {"hit_tokens": 0, "tier1_src_row": None, "ram_slots": [],
                "disk_slots": [], "promote_ram_slots": [], "evict_ops": [],
                "short_hit": 0, "skip_image_indices": []}

    def lookup_rank0(self, block_keys, max_hit_tokens):
        """Longest cached prefix as a Gloo-broadcastable RestorePlan.

        Walks the chained keys until the first miss, clamps the hit per
        Invariant 1 (multiple of ``block_tokens``, at least one uncached
        tail token), pins the matched slots against eviction, and records
        the Tier-2 promotions and evictions every rank must execute.
        ``short_hit`` is recomputed by ``restore_rank`` (it needs
        ``short_capacity``) and ``skip_image_indices`` by the serve layer
        (it needs the request's image spans).
        """
        if not self.enabled or getattr(self.decoder, "need_absorb", False):
            self.misses += 1
            return self._empty_plan()
        with self._lock:
            matched = 0
            entries = []
            for key in block_keys:
                entry = self._entry(key)
                if entry is None or (entry.ram_slot is None
                                     and entry.disk_slot is None
                                     and entry.tier1_row is None):
                    break
                entries.append(entry)
                matched += 1
            hit = clamp_hit_tokens(matched * self.block_tokens,
                                   int(max_hit_tokens))
            hit_blocks = hit // self.block_tokens
            if hit_blocks == 0:
                self.misses += 1
                return self._empty_plan()
            entries = entries[:hit_blocks]
            plan = self._empty_plan()
            plan["hit_tokens"] = hit
            # Tier-1 zero-copy path: one warm idle row holds the whole hit.
            rows = {e.tier1_row for e in entries if e.tier1_row is not None}
            if len(rows) == 1 and all(e.tier1_row is not None
                                      for e in entries):
                plan["tier1_src_row"] = int(rows.pop())
            for entry in entries:
                if plan["tier1_src_row"] is not None:
                    plan["ram_slots"].append(None)
                    plan["disk_slots"].append(None)
                    plan["promote_ram_slots"].append(None)
                    continue
                if entry.ram_slot is not None:
                    self.ram.ref(entry.ram_slot)  # in-flight pin vs eviction
                    plan["ram_slots"].append(entry.ram_slot)
                    plan["disk_slots"].append(None)
                    plan["promote_ram_slots"].append(None)
                    continue
                # Tier-3 hit: stream from disk; best-effort promote into
                # RAM (never waits on a spill — degrades to disk-direct).
                plan["ram_slots"].append(None)
                plan["disk_slots"].append(entry.disk_slot)
                slot = self._alloc_ram_slot(plan["evict_ops"])
                if slot is not None:
                    entry.ram_slot = slot
                    self._held_ram.add(slot)
                    self.ram.ref(slot)
                    plan["promote_ram_slots"].append(slot)
                else:
                    plan["promote_ram_slots"].append(None)
            for entry in entries:
                self._touch(entry)
            self.hits += 1
            return plan

    def plan_save_rank0(self, block_keys, skip_blocks):
        """SavePlan for the committed blocks ``block_keys[skip_blocks:]``.

        Allocates a Tier-2 RAM slot per new block (evicting LRU unpinned
        blocks, spilling them to Tier 3 first) and plans eager write-behind
        mirrors so later RAM evictions never wait on disk. Blocks already
        resident are skipped: saving them again would only churn slots.
        """
        plan = {"blocks": 0, "block_start": int(skip_blocks),
                "ram_slots": [], "disk_spill": [], "spill_disk_slots": [],
                "block_keys": [], "evict_ops": []}
        if not self.enabled or getattr(self.decoder, "need_absorb", False):
            return plan
        with self._lock:
            for key in block_keys[int(skip_blocks):]:
                key = bytes(key)
                entry = self.index.get(key)
                if entry is not None and (entry.ram_slot is not None
                                          or entry.disk_slot is not None):
                    continue  # already cached (Tier 2 or 3)
                if entry is None:
                    entry = _Entry()
                    self.index[key] = entry
                slot = self._alloc_ram_slot(plan["evict_ops"])
                if slot is None:
                    self.index.pop(key, None)
                    break  # RAM full with everything pinned: save nothing more
                entry.ram_slot = slot
                self._held_ram.add(slot)
                self.ram.ref(slot)  # in-flight until save_rank packs it
                self._touch(entry)
                disk_slot = self._alloc_disk_slot()
                plan["blocks"] += 1
                plan["ram_slots"].append(slot)
                plan["block_keys"].append(key.hex())
                if disk_slot is not None:
                    entry.disk_slot = disk_slot
                    entry.spilling = True
                    plan["disk_spill"].append(slot)
                    plan["spill_disk_slots"].append(disk_slot)
            return plan

    # -- GPU staging ---------------------------------------------------------------

    def _gpu(self, decoder):
        dev = self.cache.device if self.cache is not None \
            else getattr(decoder, "device", torch.device("cpu"))
        if self._stage is None:
            self._copy_stream = torch.cuda.Stream(device=dev)
            self._stage = torch.empty((STAGE_BLOCKS, self.block_bytes),
                                      dtype=torch.uint8, device=dev)
        return dev

    def _record_flat(self, layer):
        return self.cache.records[layer].view(-1, self.latent_record_bytes)

    def _index_flat(self, owner):
        return self.cache.index[owner].view(-1, self.index_head_dim)

    def _regions(self):
        rec_region = self.local_slots_per_block * self.latent_record_bytes
        idx_region = (self.local_slots_per_block * self.index_head_dim
                      * self.index_dtype.itemsize)
        return rec_region, idx_region

    def _unpack_staging(self, k, base, j0):
        """Scatter ``k`` staged blocks into the cache tables (in place)."""
        n = k * self.local_slots_per_block
        rec_region, idx_region = self._regions()
        for li, layer in enumerate(self.record_layers):
            off = li * rec_region
            src = self._stage[:k, off:off + rec_region].reshape(
                n, self.latent_record_bytes)
            self._record_flat(layer)[base + j0:base + j0 + n].copy_(src)
        idx_off0 = len(self.record_layers) * rec_region
        for oi, owner in enumerate(self.index_layers):
            off = idx_off0 + oi * idx_region
            src_u8 = self._stage[:k, off:off + idx_region].reshape(
                n, self.index_head_dim * self.index_dtype.itemsize)
            self._index_flat(owner)[base + j0:base + j0 + n] \
                .view(torch.uint8).copy_(src_u8)

    def _pack_staging(self, k, base, j0):
        """Gather ``k`` blocks of cache tables into the staging buffer."""
        n = k * self.local_slots_per_block
        rec_region, idx_region = self._regions()
        for li, layer in enumerate(self.record_layers):
            off = li * rec_region
            self._stage[:k, off:off + rec_region].reshape(
                n, self.latent_record_bytes).copy_(
                self._record_flat(layer)[base + j0:base + j0 + n])
        idx_off0 = len(self.record_layers) * rec_region
        for oi, owner in enumerate(self.index_layers):
            off = idx_off0 + oi * idx_region
            src = self._index_flat(owner)[base + j0:base + j0 + n]
            self._stage[:k, off:off + idx_region].reshape(
                n, self.index_head_dim * self.index_dtype.itemsize) \
                .copy_(src.view(torch.uint8))

    # -- restore --------------------------------------------------------------------

    def restore_rank(self, decoder, row, plan, *, total_tokens,
                     short_capacity):
        """Execute a RestorePlan on this rank; returns the honored hit length.

        Copies in place (``copy_`` into the existing tables — the captured
        decode graphs hold their addresses), batched ``STAGE_BLOCKS`` at a
        time through one staging buffer on a dedicated copy stream with
        event ordering against the compute stream. Disk reads verify
        checksums per rank; a block that fails on ANY rank truncates the
        hit on ALL ranks (the Gloo min below makes the flags identical
        everywhere) and drops the entry, so corrupted KV falls back to
        clean recompute. Then, per Invariant 2 Case B, reconstructs the
        replicated short tables via a Gloo gather over pinned host bytes.
        """
        _assert_not_overlapped("restore_rank")
        hit = int(plan.get("hit_tokens", 0))
        if hit <= 0 or not self.enabled \
                or getattr(decoder, "need_absorb", False):
            return 0
        blocks = hit // self.block_tokens
        ram_slots = list(plan.get("ram_slots") or [None] * blocks)
        disk_slots = list(plan.get("disk_slots") or [None] * blocks)
        promote_slots = list(plan.get("promote_ram_slots") or [None] * blocks)
        tier1_row = plan.get("tier1_src_row")
        base = self.cache.base_of(row)
        ram_slots += [None] * (blocks - len(ram_slots))
        disk_slots += [None] * (blocks - len(disk_slots))
        promote_slots += [None] * (blocks - len(promote_slots))

        # Eviction spills from the plan (every rank mirrors its own bytes;
        # the writer's refcount protects the victim slots until drained).
        self._enqueue_evicts(plan)

        # 1. Disk blocks: blocking reads (outside the overlapped region)
        #    with per-rank checksum verification, then a Gloo agreement on
        #    which blocks survived on every rank.
        disk_bytes = [None] * blocks
        ok = torch.ones(blocks, dtype=torch.uint8)
        for b in range(blocks):
            if ram_slots[b] is None and disk_slots[b] is not None:
                raw = self.disk.read_slot(disk_slots[b]) if self.disk else None
                if raw is None:
                    ok[b] = 0
                else:
                    disk_bytes[b] = raw
        if self.world > 1 and self.dist is not None:
            gathered = [torch.empty_like(ok) for _ in range(self.world)]
            self.dist.all_gather(gathered, ok)
            ok = torch.stack(gathered).amin(dim=0)
        bad = (ok == 0).nonzero()
        honored_blocks = int(bad[0][0]) if len(bad) else blocks
        honored = honored_blocks * self.block_tokens

        # Drop the entries past the honored prefix (rank 0 owns the index;
        # every rank releases its in-flight pins).
        with self._lock:
            if self.rank == 0:
                for b in range(honored_blocks, blocks):
                    if disk_slots[b] is not None:
                        for key, entry in list(self.index.items()):
                            if entry.disk_slot == disk_slots[b]:
                                self._drop_entry(key)
                                break
                    elif promote_slots[b] is not None:
                        for key, entry in list(self.index.items()):
                            if entry.ram_slot == promote_slots[b]:
                                self._drop_entry(key)
                                break
            if self.rank == 0 and self.ram is not None:
                # lookup_rank0 pinned these on rank 0 only; release the
                # in-flight refs here (entries still holding slots keep them
                # out of the free list via _held_ram).
                for b in range(blocks):
                    if ram_slots[b] is not None:
                        self.ram.unref(ram_slots[b])
                        self._release_ram(ram_slots[b])
                    if promote_slots[b] is not None:
                        self.ram.unref(promote_slots[b])
                        self._release_ram(promote_slots[b])
        if honored <= 0:
            return 0
        blocks = honored_blocks
        hit = honored

        # 2. GPU copy on the dedicated stream, STAGE_BLOCKS at a time.
        dev = self._gpu(decoder)
        main = torch.cuda.current_stream(dev)
        ev_in = torch.cuda.Event()
        ev_in.record(main)
        with torch.cuda.stream(self._copy_stream):
            self._copy_stream.wait_event(ev_in)
            if tier1_row is not None:
                src_base = self.cache.base_of(tier1_row)
                n = blocks * self.local_slots_per_block
                for layer in self.record_layers:
                    flat = self._record_flat(layer)
                    flat[base:base + n].copy_(flat[src_base:src_base + n])
                for owner in self.index_layers:
                    flat = self._index_flat(owner)
                    flat[base:base + n].copy_(flat[src_base:src_base + n])
            else:
                for b0 in range(0, blocks, STAGE_BLOCKS):
                    k = min(STAGE_BLOCKS, blocks - b0)
                    for j in range(k):
                        b = b0 + j
                        if ram_slots[b] is not None:
                            self._stage[j].copy_(
                                self.ram.slot_view(ram_slots[b]),
                                non_blocking=True)
                        elif disk_bytes[b] is not None:
                            host = torch.frombuffer(
                                bytearray(disk_bytes[b]), dtype=torch.uint8)
                            if promote_slots[b] is not None:
                                view = self.ram.slot_view(promote_slots[b])
                                view.copy_(host)
                                self._stage[j].copy_(view, non_blocking=True)
                            else:
                                self._stage[j].copy_(host,
                                                     non_blocking=True)
                    self._unpack_staging(
                        k, base, b0 * self.local_slots_per_block)
        ev_out = torch.cuda.Event()
        ev_out.record(self._copy_stream)
        main.wait_event(ev_out)

        # 3. Invariant 2 Case B: rebuild the replicated short tables.
        self.reconstruct_short(row, hit, int(short_capacity),
                               int(total_tokens))

        decoder.append([row], hit)
        self.tokens_restored += hit
        return hit

    def reconstruct_short(self, row, hit_tokens, short_capacity,
                          total_tokens):
        """Rebuild ``cache.short`` / ``cache.short_index`` for a hit prefix.

        Case A (``hit >= S`` and ``total > S``) reads nothing below the
        short capacity and needs no collective, so it returns 0. Case B
        gathers each rank's just-restored owned slice (position ``p`` is
        owned by rank ``p % world`` at local slot ``p // world`` — the first
        ``short_hit // world`` slots of the row) over the Gloo group,
        interleaves ``(world, owned, bytes) -> (short_hit, bytes)`` on CPU,
        and copies once into the replicated tables at ``row * S``.
        """
        S = int(short_capacity)
        if S <= 0 or hit_tokens <= 0 or not getattr(self.cache, "short", {}):
            return 0
        if hit_tokens >= S and total_tokens > S:
            return 0  # Case A: nothing reads the short tables
        short_hit = min(int(hit_tokens), S)
        if short_hit % self.world:
            raise ValueError(
                f"short_hit {short_hit} must split evenly over world "
                f"{self.world} (Invariant 2 interleave)")
        owned = short_hit // self.world
        base = self.cache.base_of(row)
        dev = self.cache.device
        for layer in self.record_layers:
            flat = self._record_flat(layer)
            part = _pinned_empty(owned, self.latent_record_bytes)
            part.copy_(flat[base:base + owned].cpu())
            parts = [torch.empty_like(part) for _ in range(self.world)]
            if self.world > 1 and self.dist is not None:
                self.dist.all_gather(parts, part)
            else:
                parts = [part]
            inter = torch.stack(parts).permute(1, 0, 2).reshape(
                short_hit, self.latent_record_bytes)
            self.cache.short[layer].view(
                -1, self.latent_record_bytes
            )[row * S:row * S + short_hit].copy_(inter.to(dev),
                                                 non_blocking=True)
        item = self.index_dtype.itemsize
        dim_bytes = self.index_head_dim * item
        for owner in self.index_layers:
            table_u8 = self.cache.index[owner].view(-1, self.index_head_dim) \
                .view(torch.uint8)
            part = _pinned_empty(owned, dim_bytes)
            part.copy_(table_u8[base:base + owned].cpu())
            parts = [torch.empty_like(part) for _ in range(self.world)]
            if self.world > 1 and self.dist is not None:
                self.dist.all_gather(parts, part)
            else:
                parts = [part]
            inter = torch.stack(parts).permute(1, 0, 2).reshape(
                short_hit, dim_bytes).view(self.index_dtype)
            self.cache.short_index[owner][row * S:row * S + short_hit] \
                .copy_(inter.to(dev), non_blocking=True)
        return short_hit

    # -- save ----------------------------------------------------------------------

    def save_rank(self, decoder, row, save_plan):
        """Pack committed blocks GPU -> staging -> pinned RAM on the copy stream.

        The D2H copy completes (event wait) before returning so a later
        ``decoder.release`` / ``cache.relocate`` of the row can never race
        the pack; the Tier-3 spill then drains on the writer thread, which
        waits on the pack event before touching a RAM slot.
        """
        _assert_not_overlapped("save_rank")
        blocks = int(save_plan.get("blocks", 0))
        if blocks <= 0 or not self.enabled \
                or getattr(decoder, "need_absorb", False):
            return 0
        start = int(save_plan.get("block_start", 0))
        ram_slots = list(save_plan["ram_slots"])
        keys = [bytes.fromhex(k) for k in save_plan.get("block_keys", [])]
        spill = list(save_plan.get("disk_spill", []))
        spill_disk = list(save_plan.get("spill_disk_slots", []))
        base = self.cache.base_of(row)
        dev = self._gpu(decoder)
        # Eviction spills planned by rank 0 (victim RAM bytes -> Tier 3) run
        # on every rank before the new packs reuse allocator state.
        self._enqueue_evicts(save_plan)
        main = torch.cuda.current_stream(dev)
        ev_in = torch.cuda.Event()
        ev_in.record(main)
        events = {}
        with torch.cuda.stream(self._copy_stream):
            self._copy_stream.wait_event(ev_in)
            for b0 in range(0, blocks, STAGE_BLOCKS):
                k = min(STAGE_BLOCKS, blocks - b0)
                self._pack_staging(k, base,
                                   (start + b0) * self.local_slots_per_block)
                for j in range(k):
                    self.ram.slot_view(ram_slots[b0 + j]).copy_(
                        self._stage[j], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self._copy_stream)
                events[b0] = ev
        for ev in events.values():
            ev.synchronize()  # D2H complete before any release/relocate
        spill_set = dict(zip(spill, spill_disk))
        for b0 in range(0, blocks, STAGE_BLOCKS):
            for j in range(min(STAGE_BLOCKS, blocks - b0)):
                slot = ram_slots[b0 + j]
                if slot in spill_set:
                    key = keys[b0 + j] if b0 + j < len(keys) else b""

                    def on_done(s=slot, k=key):
                        if self.rank == 0:
                            with self._lock:
                                entry = self._entry(k)
                                if entry is not None:
                                    entry.spilling = False
                            self._release_ram(s)

                    self._writer.enqueue(slot, spill_set[slot], key,
                                         events[b0], on_done=on_done)
        if self.rank == 0:
            with self._lock:
                for slot in ram_slots:
                    self.ram.unref(slot)  # packed: no longer in-flight
        self.tokens_saved += blocks * self.block_tokens
        return blocks * self.block_tokens

    # -- Tier 1 bookkeeping (serve layer calls these around BatchLoop) -------------

    def mark_tier1(self, row, block_keys, n_blocks):
        """Rank 0: record that warm idle GPU ``row`` holds ``n_blocks`` keys."""
        if self.rank != 0 or not self.enabled:
            return
        with self._lock:
            for key in block_keys[:n_blocks]:
                entry = self.index.get(bytes(key))
                if entry is None:
                    entry = _Entry()
                    self.index[bytes(key)] = entry
                entry.tier1_row = int(row)
                self._touch(entry)

    def drop_tier1(self, row):
        """Rank 0: forget Tier-1 rows (the GPU copy is gone; tiers 2/3 stay)."""
        if self.rank != 0:
            return
        with self._lock:
            for entry in self.index.values():
                if entry.tier1_row == int(row):
                    entry.tier1_row = None

    def pin_block(self, block_key, pinned=True):
        """Rank 0: freeze an entry against eviction while a request uses it."""
        if self.rank != 0:
            return
        with self._lock:
            entry = self._entry(block_key)
            if entry is not None:
                entry.pinned = bool(pinned)

    # -- lifecycle --------------------------------------------------------------------

    def stats(self):
        return {"hits": self.hits, "misses": self.misses,
                "tokens_restored": self.tokens_restored,
                "tokens_saved": self.tokens_saved,
                "entries": len(self.index),
                "ram_free": len(self.free_ram) if self.rank == 0 else None,
                "ram_slots": self.num_ram_slots,
                "disk_free": len(self.free_disk) if self.rank == 0 else None,
                "disk_slots": self.num_disk_slots,
                "pinned_ram": bool(self.ram and self.ram.pinned),
                "direct": bool(self.disk and self.disk._direct)}

    def flush_and_close(self):
        """Drain the write-behind queue and persist the manifests (SIGTERM)."""
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            self._writer.wait_idle(timeout=120)
            self._writer.drain(timeout=30)
        with self._lock:
            if self.disk is not None:
                entries = {k.hex(): e.disk_slot
                           for k, e in self.index.items()
                           if e.disk_slot is not None} \
                    if self.rank == 0 else (self._disk_manifest_seed or {})
                self.disk.save_manifest(entries)
        if self.disk is not None:
            self.disk.close()
        if self.ram is not None:
            self.ram.close()
