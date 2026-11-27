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
    a4_val = (a4_dir if a4_dir is not None
              else (env.get("HY4_MOE_A4") or None))
    _feed(h, a4_sidecar_digest(a4_val))
    _feed(h, env.get("HY4_MOE_A4_MIN_ROWS", "none"))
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
    start, iterating to a fixed point so back-to-back images that share a
    block boundary cannot leave the rounded hit inside an earlier image.
    """
    hit = min(int(matched_block_tokens), int(total_tokens) - 1)
    hit = (hit // block_tokens) * block_tokens
    spans = sorted(_normalize_images(image_spans, ()), reverse=True)
    changed = True
    while changed and hit > 0:
        changed = False
        for (start, end, _grid, _dig) in spans:
            if start < hit < end:
                hit = (start // block_tokens) * block_tokens
                changed = True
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
        self._ref_lock = threading.Lock()
        self.slabs = []
        all_pinned = bool(pin and self.num_slots > 0)
        left = self.num_slots
        while left > 0:
            n = min(self.slab_blocks, left)
            slab = None
            if pin:
                try:
                    slab = torch.empty(n, self.block_bytes, dtype=torch.uint8,
                                       pin_memory=True)
                except (RuntimeError, NotImplementedError):
                    slab = None
                    all_pinned = False
            if slab is None:
                slab = torch.empty(n, self.block_bytes, dtype=torch.uint8)
            slab.zero_()  # fault every page in now, never mid-request
            self.slabs.append(slab)
            left -= n
        self.pinned = all_pinned

    def ref(self, slot):
        with self._ref_lock:
            self.refcount[slot] += 1

    def unref(self, slot):
        with self._ref_lock:
            self.refcount[slot] -= 1
            return self.refcount[slot]

    def refed(self, slot):
        with self._ref_lock:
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
        self._io_lock = threading.RLock()  # guards _fd, _direct, _align_buf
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

    def _write_raw(self, slot, payload_mv):
        off = slot * self.stride
        with self._io_lock:
            if self._direct:
                buf = self._aligned(self.stride)
                buf[:self.block_bytes] = payload_mv
                if self.stride != self.block_bytes:
                    buf[self.block_bytes:self.stride] = b"\x00" * (
                        self.stride - self.block_bytes)
                try:
                    written = 0
                    mv = memoryview(buf)
                    while written < self.stride:
                        w = os.pwrite(self._fd, mv[written:self.stride],
                                      off + written)
                        if w <= 0:
                            raise OSError("short O_DIRECT pwrite")
                        written += w
                    return
                except OSError:
                    self._go_buffered()
            written = 0
            while written < self.block_bytes:
                w = os.pwrite(self._fd, payload_mv[written:self.block_bytes],
                              off + written)
                if w <= 0:
                    raise OSError("short pwrite")
                written += w

    def _read_raw(self, slot, n):
        off = slot * self.stride
        with self._io_lock:
            if self._direct:
                buf = self._aligned(self.stride)
                try:
                    got = 0
                    mv = memoryview(buf)
                    while got < self.stride:
                        r = os.preadv(self._fd, [mv[got:self.stride]],
                                      off + got)
                        if r <= 0:
                            break
                        got += r
                    if got == self.stride:
                        return bytearray(mv[:n])
                except OSError:
                    pass
                self._go_buffered()
            out = bytearray(n)
            mv = memoryview(out)
            got = 0
            while got < n:
                r = os.preadv(self._fd, [mv[got:n]], off + got)
                if r <= 0:
                    break
                got += r
            return out if got == n else None

    # -- checked slot API -----------------------------------------------------

    def write_slot(self, slot, payload):
        """Write one block payload; returns its 8-byte BLAKE2b checksum."""
        mv = memoryview(payload).cast("B")
        if len(mv) != self.block_bytes:
            raise ValueError(f"payload {len(mv)} != block_bytes "
                             f"{self.block_bytes}")
        checksum = hashlib.blake2b(mv, digest_size=8).digest()
        self._write_raw(slot, mv)
        with self._lock:
            self.checksums[slot] = checksum
        return checksum

    def read_slot(self, slot):
        """Read one block payload (bytearray), or None on miss/corruption.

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
        with self._lock:
            slots_snap = {str(s): c.hex() for s, c in self.checksums.items()}
        doc = {"version": 1,
               "namespace": self.namespace_id.hex(),
               "rank": self.rank,
               "block_bytes": self.block_bytes,
               "stride": self.stride,
               "slots": slots_snap,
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
        with self._lock:
            self.checksums = {
                int(s): bytes.fromhex(c)
                for s, c in doc.get("slots", {}).items()
                if 0 <= int(s) < self.num_slots
            }
        return {
            k: int(v)
            for k, v in doc.get("blocks", {}).items()
            if 0 <= int(v) < self.num_slots
        }

    def close(self):
        with self._io_lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
            if self._align_buf is not None:
                self._align_buf.close()
                self._align_buf = None


# --- background write-behind spill --------------------------------------------

class _DiskWriter(threading.Thread):
    """Low-priority Tier-2 -> Tier-3 mirror thread (one per rank).

    Holds a single refcount on the source RAM slot for the duration of the
    NVMe write (never touching CUDA on this worker thread; callers synchronize
    D2H on the main thread before enqueuing). Calls ``on_done(ok)`` after
    releasing the slot refcount, and periodically checkpoints the on-disk
    manifest so unclean crashes retain committed Tier-3 blocks.
    """

    def __init__(self, ram_pool, disk_pool, *, manifest_cb=None,
                 checkpoint_every=64, checkpoint_interval_s=60.0):
        super().__init__(daemon=True, name="hy4-pc-disk-writer")
        self.ram = ram_pool
        self.disk = disk_pool
        self._manifest_cb = manifest_cb
        self._checkpoint_every = int(checkpoint_every)
        self._checkpoint_interval_s = float(checkpoint_interval_s)
        self._writes_since_ckpt = 0
        self._last_ckpt = 0.0
        self.q = queue.Queue()
        self._outstanding = 0
        self._outstanding_cv = threading.Condition()

    def enqueue(self, ram_slot, disk_slot, block_key, *, on_done=None,
                already_refed=False):
        if not already_refed:
            self.ram.ref(ram_slot)
        with self._outstanding_cv:
            self._outstanding += 1
        self.q.put((ram_slot, disk_slot, block_key, on_done))

    def run(self):
        import time as _time

        self._last_ckpt = _time.monotonic()
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                break
            ram_slot, disk_slot, _key, on_done = item
            ok = False
            try:
                view = self.ram.slot_view(ram_slot)
                self.disk.write_slot(disk_slot, memoryview(view.numpy()))
                ok = True
            except Exception as exc:
                print(f"[hy4-pc r{self.disk.rank}] disk spill failed "
                      f"slot={disk_slot}: {exc}", flush=True)
            finally:
                self.ram.unref(ram_slot)
                if on_done is not None:
                    try:
                        on_done(ok)
                    except Exception:
                        pass
                if ok and self._manifest_cb is not None:
                    self._writes_since_ckpt += 1
                    now = _time.monotonic()
                    if (self._writes_since_ckpt >= self._checkpoint_every
                            or now - self._last_ckpt >= self._checkpoint_interval_s):
                        try:
                            self._manifest_cb()
                            self._writes_since_ckpt = 0
                            self._last_ckpt = now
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
                 "last_used", "spilling", "_key")

    def __init__(self):
        self.ram_slot = None
        self.disk_slot = None
        self.tier1_row = None
        self.pinned = False
        self.last_used = 0
        self.spilling = False
        self._key: "bytes | None" = None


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
                 cache_dir, ctx, decoder, dist_group=None,
                 model_dir=_MODEL_DIR_DEFAULT):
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
        self.model_dir = model_dir
        # Fused-record caches only: the eager BF16 latent path has no stable
        # serialized form, and legacy MTP absorb without DFly2 would need a
        # draft KV layer this module does not key. Both run with the cache
        # off — restore is refused, every request recomputes normally.
        self.enabled = bool(
            geometry_ok and (self.ram_gb > 0 or self.disk_gb > 0)
            and not self._need_absorb())

        self.namespace_id = compute_namespace_id(
            world=self.world, block_tokens=self.block_tokens,
            page_size=self.page_size, record_layers=self.record_layers,
            index_layers=self.index_layers,
            latent_record_bytes=self.latent_record_bytes,
            index_head_dim=self.index_head_dim, index_dtype=self.index_dtype,
            model_dir=self.model_dir,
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

        # Rank-0 authoritative index (OrderedDict maintained in LRU order).
        self.index = OrderedDict()          # block_key(bytes) -> _Entry
        self._clock = 0
        self._lock = threading.RLock()
        self.free_ram = deque()
        self._free_ram_set = set()
        self.free_disk = deque()
        self._free_disk_set = set()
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
            self._free_ram_set = set(range(self.num_ram_slots))
        if self.rank == 0 and self.disk is not None:
            used_disk = set()
            for khex, slot in self._disk_manifest_seed.items():
                slot = int(slot)
                if not (0 <= slot < self.num_disk_slots) or slot in used_disk:
                    continue
                used_disk.add(slot)
                kbytes = bytes.fromhex(khex)
                entry = _Entry()
                entry._key = kbytes
                entry.disk_slot = slot
                self.index[kbytes] = entry
            free_list = [s for s in range(self.num_disk_slots)
                         if s not in used_disk]
            self.free_disk = deque(free_list)
            self._free_disk_set = set(free_list)
        if self.ram is not None and self.disk is not None:
            self._writer = _DiskWriter(
                self.ram, self.disk, manifest_cb=self._checkpoint_manifest)
            self._writer.start()

        # Pre-allocate GPU staging at boot (post-graph-capture) to avoid
        # steady-state request-time VRAM allocations.
        self._stage = None
        self._copy_stream = None
        self._short_send_buf = None
        self._short_recv_bufs = None
        if (self.enabled and self.cache is not None
                and getattr(self.cache, "device", None) is not None
                and self.cache.device.type == "cuda"):
            self._gpu(decoder)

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

    def _need_absorb(self):
        """True when this decode path has no serializable KV to key.

        The serve layer sets ``decoder.need_absorb`` for its own absorb
        decisions; a legacy MTP draft (``weights.draft`` present, no DFly2)
        adds a draft KV layer that this module does not key. Both run with
        the cache off so restore and save are refused and every request
        recomputes normally.
        """
        if getattr(self.decoder, "need_absorb", False):
            return True
        weights = getattr(self.decoder, "weights", None)
        return (getattr(weights, "draft", None) is not None
                and not getattr(self.decoder, "has_dfly", False))

    def _touch(self, entry, key=None):
        """Mark ``entry`` most-recently-used.

        LRU order is tracked by the ``self.index`` OrderedDict, so touching an
        entry moves its key to the end; ``_alloc_ram_slot`` and
        ``_alloc_disk_slot`` scan ``self.index`` oldest-first.
        """
        self._clock += 1
        entry.last_used = self._clock
        if key is None:
            key = getattr(entry, "_key", None)
        if key is not None:
            key = bytes(key)
            if self.index.get(key) is entry:
                self.index.move_to_end(key)
                entry._key = key

    def _entry(self, block_key):
        return self.index.get(bytes(block_key))

    def _release_ram(self, slot):
        """Return an unheld, unbusy RAM slot to the rank-0 free list."""
        if self.rank != 0 or self.ram is None or slot is None:
            return
        with self._lock:
            if (slot not in self._held_ram and not self.ram.refed(slot)
                    and slot not in self._free_ram_set):
                self.free_ram.append(slot)
                self._free_ram_set.add(slot)

    def _free_disk_slot(self, slot):
        """Return an unused disk slot to the rank-0 free list."""
        if self.rank != 0 or self.disk is None or slot is None:
            return
        with self._lock:
            if slot not in self._free_disk_set:
                self.free_disk.append(slot)
                self._free_disk_set.add(slot)

    def _free_entry_ram(self, entry):
        """Detach an entry's RAM slot (spill or discard decides the rest)."""
        slot = entry.ram_slot
        entry.ram_slot = None
        if slot is not None:
            self._held_ram.discard(slot)
            self._release_ram(slot)

    def _drop_entry(self, key):
        """Remove an entry and release its tier slots (a corrupt disk slot
        is forgotten but stays reusable — its bytes are simply overwritten)."""
        entry = self.index.pop(bytes(key), None)
        if entry is None:
            return
        if entry.ram_slot is not None and self.ram is not None:
            self._free_entry_ram(entry)
        if entry.disk_slot is not None and self.disk is not None:
            dslot = entry.disk_slot
            entry.disk_slot = None
            self.disk.forget(dslot)
            self._free_disk_slot(dslot)

    def _record_evict(self, evict_ops, key, entry, ram_slot):
        """Plan a victim's Tier-3 spill (all ranks mirror it from the plan)."""
        entry.spilling = True
        evict_ops.append({"ram_slot": int(ram_slot),
                          "disk_slot": int(entry.disk_slot),
                          "block_key": bytes(key).hex()})

    def _alloc_ram_slot(self, evict_ops):
        """Rank-0 RAM allocator: free slot, else evict the LRU unpinned one.

        Skips any slot that is pinned, actively spilling, or carrying a live
        in-flight reader/writer refcount. An evicted block not yet on Tier 3
        gets a disk slot and a write-behind spill recorded in ``evict_ops``;
        its RAM slot takes ONE refcount here, which ``_enqueue_evicts``
        transfers into ``_DiskWriter`` (``already_refed=True`` on rank 0) so
        completion brings the refcount cleanly back to 0 and returns the slot.
        """
        if self.ram is None:
            return None
        if self.free_ram:
            slot = self.free_ram.popleft()
            self._free_ram_set.discard(slot)
            return slot
        for key, entry in list(self.index.items()):  # oldest (LRU) first
            if (entry.ram_slot is None or entry.pinned or entry.spilling
                    or self.ram.refed(entry.ram_slot)):
                continue
            ram_slot = entry.ram_slot
            entry.ram_slot = None
            self._held_ram.discard(ram_slot)
            was_on_disk = entry.disk_slot is not None
            if self.disk is not None and not was_on_disk:
                entry.disk_slot = self._alloc_disk_slot()
                if entry.disk_slot is not None:
                    # Single refcount owned until _DiskWriter finishes spilling.
                    self.ram.ref(ram_slot)
                    self._record_evict(evict_ops, key, entry, ram_slot)
                    if self.free_ram:
                        slot = self.free_ram.popleft()
                        self._free_ram_set.discard(slot)
                        return slot
                    continue
            if entry.disk_slot is None and entry.tier1_row is None:
                self.index.pop(key, None)  # lost from every tier
            return ram_slot
        return None

    def _alloc_disk_slot(self):
        """Rank-0 disk allocator: free slot, else evict an LRU disk copy."""
        if self.disk is None:
            return None
        if self.free_disk:
            slot = self.free_disk.popleft()
            self._free_disk_set.discard(slot)
            return slot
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

    def _spill_done_cb(self, ram_slot, disk_slot, key_bytes):
        """Rank-0 callback after one Tier-3 spill attempt completes."""
        def on_done(ok, s=ram_slot, d=disk_slot, k=key_bytes):
            if self.rank != 0:
                return
            with self._lock:
                entry = self.index.get(k)
                if entry is not None:
                    entry.spilling = False
                    if not ok and entry.disk_slot == d:
                        entry.disk_slot = None
                        if self.disk is not None:
                            self.disk.forget(d)
                        self._free_disk_slot(d)
                        if entry.ram_slot is None and entry.tier1_row is None:
                            self.index.pop(k, None)
                self._release_ram(s)
        return on_done

    def _enqueue_evicts(self, plan):
        """Every rank drains its own bytes for the plan's eviction spills."""
        ops = plan.get("evict_ops") or ()
        if not ops:
            return
        if self._writer is None:
            # No writer (e.g. disk disabled): release any rank-0 pre-pins safely.
            if self.rank == 0 and self.ram is not None:
                with self._lock:
                    for op in ops:
                        s = int(op["ram_slot"])
                        if self.ram.refed(s):
                            self.ram.unref(s)
                        self._release_ram(s)
            return
        for op in ops:
            slot = int(op["ram_slot"])
            dslot = int(op["disk_slot"])
            kbytes = bytes.fromhex(op["block_key"])
            on_done = (self._spill_done_cb(slot, dslot, kbytes)
                       if self.rank == 0 else None)
            # Rank 0 already took the single refcount in _alloc_ram_slot;
            # followers take their own refcount on enqueue.
            self._writer.enqueue(
                slot, dslot, kbytes, on_done=on_done,
                already_refed=(self.rank == 0))

    def _checkpoint_manifest(self):
        """Persist this rank's disk manifest atomically (periodic/shutdown)."""
        if self.disk is None or self._closed:
            return
        with self._lock:
            if self.rank == 0:
                entries = {k.hex(): e.disk_slot
                           for k, e in self.index.items()
                           if e.disk_slot is not None and not e.spilling}
            else:
                entries = self._disk_manifest_seed or {}
        self.disk.save_manifest(entries)

    # -- lookup / plans -----------------------------------------------------------

    def _empty_plan(self):
        return {"hit_tokens": 0, "tier1_src_row": None, "ram_slots": [],
                "disk_slots": [], "promote_ram_slots": [], "block_keys": [],
                "evict_ops": [], "short_hit": 0, "skip_image_indices": []}

    def peek_tier1_row(self, block_keys, max_hit_tokens, *, image_spans=()):
        """Rank 0 read-only probe: return the warm GPU row holding the hit, or None.

        Does not mutate LRU order or pin RAM slots; used by the scheduler to
        prefer reusing a warm idle row in place (zero-copy Tier-1 hit).
        """
        if self.rank != 0 or not self.enabled or self._need_absorb():
            return None
        with self._lock:
            entries = []
            for key in block_keys:
                entry = self._entry(key)
                if entry is None or (entry.ram_slot is None
                                     and entry.disk_slot is None
                                     and entry.tier1_row is None):
                    break
                entries.append(entry)
            hit = clamp_hit_tokens(len(entries) * self.block_tokens,
                                   int(max_hit_tokens), image_spans,
                                   self.block_tokens)
            hit_blocks = hit // self.block_tokens
            if hit_blocks <= 0:
                return None
            head = entries[:hit_blocks]
            rows = {e.tier1_row for e in head if e.tier1_row is not None}
            if len(rows) == 1 and all(e.tier1_row is not None for e in head):
                return int(rows.pop())
            return None

    def lookup_rank0(self, block_keys, max_hit_tokens, *, image_spans=()):
        """Longest cached prefix as a Gloo-broadcastable RestorePlan.

        Walks the chained keys until the first miss, clamps the hit per
        Invariant 1 (multiple of ``block_tokens``, at least one uncached
        tail token) AND Invariant 3.3 (never strictly inside an image span,
        via ``image_spans``), pins the matched slots against eviction, and
        records the Tier-2 promotions and evictions every rank must execute.
        """
        if not self.enabled or self._need_absorb():
            self.misses += 1
            return self._empty_plan()
        with self._lock:
            entries = []
            matched_keys = []
            for key in block_keys:
                entry = self._entry(key)
                if entry is None or (entry.ram_slot is None
                                     and entry.disk_slot is None
                                     and entry.tier1_row is None):
                    break
                entries.append(entry)
                matched_keys.append(bytes(key))
            hit = clamp_hit_tokens(len(entries) * self.block_tokens,
                                   int(max_hit_tokens), image_spans,
                                   self.block_tokens)
            hit_blocks = hit // self.block_tokens
            if hit_blocks == 0:
                self.misses += 1
                return self._empty_plan()
            entries = entries[:hit_blocks]
            matched_keys = matched_keys[:hit_blocks]

            # Tier-1 zero-copy/D2D path: one warm idle row holds the whole hit.
            rows = {e.tier1_row for e in entries if e.tier1_row is not None}
            tier1_src = (int(rows.pop())
                         if len(rows) == 1 and all(e.tier1_row is not None
                                                   for e in entries)
                         else None)
            if tier1_src is None and any(
                e.ram_slot is None and e.disk_slot is None for e in entries
            ):
                # Some block lacks Tier-2/3 backing while the full match spans
                # multiple rows: pick the longer of the Tier-2/3-backed prefix
                # or the single-row Tier-1 prefix so every restored block has
                # an actual backing source.
                t23_n = 0
                for e in entries:
                    if e.ram_slot is None and e.disk_slot is None:
                        break
                    t23_n += 1
                t23_hit = clamp_hit_tokens(t23_n * self.block_tokens,
                                           int(max_hit_tokens), image_spans,
                                           self.block_tokens)
                t1_row0 = entries[0].tier1_row
                t1_n = 0
                if t1_row0 is not None:
                    for e in entries:
                        if e.tier1_row != t1_row0:
                            break
                        t1_n += 1
                t1_hit = clamp_hit_tokens(t1_n * self.block_tokens,
                                          int(max_hit_tokens), image_spans,
                                          self.block_tokens)
                if t1_hit >= t23_hit and t1_hit > 0:
                    hit = t1_hit
                    tier1_src = int(t1_row0)
                elif t23_hit > 0:
                    hit = t23_hit
                else:
                    self.misses += 1
                    return self._empty_plan()
                hit_blocks = hit // self.block_tokens
                entries = entries[:hit_blocks]
                matched_keys = matched_keys[:hit_blocks]

            plan = self._empty_plan()
            plan["hit_tokens"] = hit
            plan["block_keys"] = [k.hex() for k in matched_keys]
            plan["tier1_src_row"] = tier1_src
            for entry in entries:
                if tier1_src is not None:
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
                # Do NOT publish entry.ram_slot until restore_rank verifies
                # the disk checksum and populates the RAM slot.
                plan["ram_slots"].append(None)
                plan["disk_slots"].append(entry.disk_slot)
                slot = self._alloc_ram_slot(plan["evict_ops"])
                if slot is not None:
                    self._held_ram.add(slot)
                    self.ram.ref(slot)
                    plan["promote_ram_slots"].append(slot)
                else:
                    plan["promote_ram_slots"].append(None)
            for entry, key in zip(entries, matched_keys):
                self._touch(entry, key)
            self.hits += 1
            return plan

    def plan_save_rank0(self, block_keys, skip_blocks):
        """SavePlan for the committed blocks ``block_keys[skip_blocks:]``.

        Allocates a Tier-2 RAM slot per new block (evicting LRU unpinned
        unreferenced blocks, spilling them to Tier 3 first) and plans eager
        write-behind mirrors so later RAM evictions never wait on disk. Blocks
        already resident are skipped; ``row_blocks`` carries the exact GPU
        row-block index of each saved entry so ``save_rank`` never packs the
        wrong block.
        """
        plan = {"blocks": 0, "row_blocks": [], "ram_slots": [],
                "disk_spill": [], "spill_disk_slots": [], "block_keys": [],
                "evict_ops": []}
        if not self.enabled or self._need_absorb():
            return plan
        with self._lock:
            for i, key in enumerate(block_keys):
                if i < int(skip_blocks):
                    continue
                key = bytes(key)
                entry = self.index.get(key)
                if entry is not None and (entry.ram_slot is not None
                                          or entry.disk_slot is not None):
                    continue  # already cached (Tier 2 or 3)
                created = entry is None
                if created:
                    entry = _Entry()
                    entry._key = key
                    self.index[key] = entry
                slot = self._alloc_ram_slot(plan["evict_ops"])
                if slot is None:
                    if created:
                        self.index.pop(key, None)
                    break  # RAM full with everything pinned/refed: stop saving
                entry.ram_slot = slot
                self._held_ram.add(slot)
                self.ram.ref(slot)  # in-flight until save_rank packs it
                self._touch(entry, key)
                disk_slot = self._alloc_disk_slot()
                plan["blocks"] += 1
                plan["row_blocks"].append(i)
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
            stage_n = max(STAGE_BLOCKS, self.world)
            self._stage = torch.empty((stage_n, self.block_bytes),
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
        """Scatter ``k`` staged blocks into the cache tables (in place).

        Uses 3-D ``.view(k, L, row_bytes)`` rather than ``.reshape(k * L, ...)``
        because ``self._stage[:k, off:off+region]`` is strided across ``k`` for
        ``k > 1``; ``.view`` guarantees zero-copy in-place slicing.
        """
        L = self.local_slots_per_block
        n = k * L
        rec_region, idx_region = self._regions()
        for li, layer in enumerate(self.record_layers):
            off = li * rec_region
            src = self._stage[:k, off:off + rec_region].view(
                k, L, self.latent_record_bytes)
            self._record_flat(layer)[base + j0:base + j0 + n].view(
                k, L, self.latent_record_bytes).copy_(src)
        idx_off0 = len(self.record_layers) * rec_region
        dim_bytes = self.index_head_dim * self.index_dtype.itemsize
        for oi, owner in enumerate(self.index_layers):
            off = idx_off0 + oi * idx_region
            src_u8 = self._stage[:k, off:off + idx_region].view(
                k, L, dim_bytes)
            self._index_flat(owner)[base + j0:base + j0 + n] \
                .view(torch.uint8).view(k, L, dim_bytes).copy_(src_u8)

    def _pack_staging(self, k, base, j0):
        """Gather ``k`` blocks of cache tables into the staging buffer.

        Uses 3-D ``.view(k, L, row_bytes)`` on ``self._stage[:k, off:...]``;
        ``.reshape(k * L, ...)`` on a non-contiguous 2-D slice returns a copy,
        which would silently drop writes for any ``k > 1``.
        """
        L = self.local_slots_per_block
        n = k * L
        rec_region, idx_region = self._regions()
        for li, layer in enumerate(self.record_layers):
            off = li * rec_region
            dst = self._stage[:k, off:off + rec_region].view(
                k, L, self.latent_record_bytes)
            dst.copy_(self._record_flat(layer)[base + j0:base + j0 + n].view(
                k, L, self.latent_record_bytes))
        idx_off0 = len(self.record_layers) * rec_region
        dim_bytes = self.index_head_dim * self.index_dtype.itemsize
        for oi, owner in enumerate(self.index_layers):
            off = idx_off0 + oi * idx_region
            src = self._index_flat(owner)[base + j0:base + j0 + n] \
                .view(torch.uint8).view(k, L, dim_bytes)
            self._stage[:k, off:off + idx_region].view(
                k, L, dim_bytes).copy_(src)

    # -- restore --------------------------------------------------------------------

    def restore_rank(self, decoder, row, plan, *, total_tokens,
                     short_capacity, image_spans=()):
        """Execute a RestorePlan on this rank; returns the honored hit length.

        Copies in place into the existing cache tensors on a dedicated copy
        stream, verifies Tier-3 disk checksums across all ranks via Gloo min,
        clamps any truncated hit against ``image_spans`` (Invariant 3.3),
        reconstructs short-KV tables when Case B applies, and releases all
        in-flight RAM refcounts only after the H2D copy event completes.
        """
        _assert_not_overlapped("restore_rank")
        self._enqueue_evicts(plan)
        hit = int(plan.get("hit_tokens", 0))
        blocks = hit // self.block_tokens if hit > 0 else 0
        ram_slots = list(plan.get("ram_slots") or [None] * blocks)
        disk_slots = list(plan.get("disk_slots") or [None] * blocks)
        promote_slots = list(plan.get("promote_ram_slots") or [None] * blocks)
        block_keys = [bytes.fromhex(k) for k in (plan.get("block_keys") or ())]
        ram_slots += [None] * (blocks - len(ram_slots))
        disk_slots += [None] * (blocks - len(disk_slots))
        promote_slots += [None] * (blocks - len(promote_slots))

        if hit <= 0 or not self.enabled or self._need_absorb():
            if self.rank == 0:
                with self._lock:
                    for pslot in promote_slots:
                        if pslot is not None:
                            self._held_ram.discard(pslot)
            self._unref_restore_pins(ram_slots, promote_slots)
            return 0

        tier1_row = plan.get("tier1_src_row")
        base = self.cache.base_of(row)
        ev_out = None
        try:
            # 1. Disk blocks: blocking reads (outside the overlapped region)
            #    with per-rank checksum verification, then a Gloo agreement
            #    only when at least one block reads from disk.
            disk_bytes = [None] * blocks
            has_disk = any(
                ram_slots[b] is None and disk_slots[b] is not None
                for b in range(blocks)
            )
            ok = torch.ones(blocks, dtype=torch.uint8)
            if has_disk:
                for b in range(blocks):
                    if ram_slots[b] is None and disk_slots[b] is not None:
                        raw = (self.disk.read_slot(disk_slots[b])
                               if self.disk else None)
                        if raw is None:
                            ok[b] = 0
                        else:
                            disk_bytes[b] = raw
                if self.world > 1 and self.dist is not None:
                    gathered = [torch.empty_like(ok)
                                for _ in range(self.world)]
                    self.dist.all_gather(gathered, ok)
                    ok = torch.stack(gathered).amin(dim=0)

            bad = (ok == 0).nonzero()
            raw_honored_blocks = int(bad[0][0]) if len(bad) else blocks
            # Clamp post-checksum hit against image spans (Invariant 3.3) so a
            # truncated restore never lands strictly inside an image span.
            honored = clamp_hit_tokens(
                raw_honored_blocks * self.block_tokens,
                int(total_tokens), image_spans, self.block_tokens,
            )
            honored_blocks = honored // self.block_tokens

            # Clean up entries for failed disk blocks and undo unpopulated
            # RAM promotions past the honored prefix (without dropping valid
            # disk entries truncated solely by an image-span clamp).
            if honored_blocks < blocks:
                if self.disk is not None:
                    for b in range(blocks):
                        if ok[b] == 0 and disk_slots[b] is not None:
                            self.disk.forget(disk_slots[b])
                if self.rank == 0:
                    with self._lock:
                        for b in range(honored_blocks, blocks):
                            key = (block_keys[b] if b < len(block_keys)
                                   else None)
                            if promote_slots[b] is not None:
                                pslot = promote_slots[b]
                                entry = (self.index.get(key)
                                         if key is not None else None)
                                if entry is not None and entry.ram_slot == pslot:
                                    entry.ram_slot = None
                                self._held_ram.discard(pslot)
                            if ok[b] == 0:
                                if key is not None:
                                    self._drop_entry(key)
                                elif disk_slots[b] is not None:
                                    for k, e in list(self.index.items()):
                                        if e.disk_slot == disk_slots[b]:
                                            self._drop_entry(k)
                                            break

            if honored <= 0:
                return 0
            blocks = honored_blocks
            hit = honored

            # 2. GPU copy on the dedicated stream, STAGE_BLOCKS at a time.
            dev = self._gpu(decoder)
            main = torch.cuda.current_stream(dev)
            ev_in = torch.cuda.Event()
            ev_in.record(main)
            host_blocks = [] if tier1_row is None else None
            short_blocks_need = (
                min(hit, int(short_capacity)) // self.block_tokens
                if (int(short_capacity) > 0
                    and getattr(self.cache, "short", {})
                    and not (hit >= int(short_capacity)
                             and int(total_tokens) > int(short_capacity)))
                else 0
            )
            with torch.cuda.stream(self._copy_stream):
                self._copy_stream.wait_event(ev_in)
                if tier1_row is not None:
                    src_base = self.cache.base_of(tier1_row)
                    if src_base != base:
                        n = blocks * self.local_slots_per_block
                        for layer in self.record_layers:
                            flat = self._record_flat(layer)
                            flat[base:base + n].copy_(
                                flat[src_base:src_base + n])
                        for owner in self.index_layers:
                            flat = self._index_flat(owner)
                            flat[base:base + n].copy_(
                                flat[src_base:src_base + n])
                else:
                    for b0 in range(0, blocks, STAGE_BLOCKS):
                        k = min(STAGE_BLOCKS, blocks - b0)
                        for j in range(k):
                            b = b0 + j
                            if ram_slots[b] is not None:
                                view = self.ram.slot_view(ram_slots[b])
                                self._stage[j].copy_(view, non_blocking=True)
                                if b < short_blocks_need:
                                    host_blocks.append(view)
                            elif disk_bytes[b] is not None:
                                host = torch.frombuffer(
                                    disk_bytes[b], dtype=torch.uint8)
                                if promote_slots[b] is not None:
                                    view = self.ram.slot_view(promote_slots[b])
                                    view.copy_(host)
                                    if self.rank == 0:
                                        with self._lock:
                                            key = (block_keys[b]
                                                   if b < len(block_keys)
                                                   else None)
                                            entry = (self.index.get(key)
                                                     if key is not None
                                                     else None)
                                            if (entry is not None
                                                    and entry.ram_slot is None):
                                                entry.ram_slot = promote_slots[b]
                                            else:
                                                self._held_ram.discard(
                                                    promote_slots[b])
                                    self._stage[j].copy_(
                                        view, non_blocking=True)
                                    if b < short_blocks_need:
                                        host_blocks.append(view)
                                else:
                                    self._stage[j].copy_(
                                        host, non_blocking=True)
                                    if b < short_blocks_need:
                                        host_blocks.append(host)
                        self._unpack_staging(
                            k, base, b0 * self.local_slots_per_block)
            ev_out = torch.cuda.Event()
            ev_out.record(self._copy_stream)
            main.wait_event(ev_out)
            # Wait for async H2D reads from pinned RAM to finish before
            # releasing slot refcounts in the finally block.
            ev_out.synchronize()

            # 3. Invariant 2 Case B: rebuild the replicated short tables.
            self.reconstruct_short(row, hit, int(short_capacity),
                                   int(total_tokens),
                                   host_blocks=host_blocks)

            decoder.append([row], hit)
            self.tokens_restored += hit
            return hit
        finally:
            if ev_out is not None:
                try:
                    ev_out.synchronize()
                except Exception:
                    pass
            self._unref_restore_pins(ram_slots, promote_slots)

    def _unref_restore_pins(self, ram_slots, promote_slots):
        """Rank 0: release in-flight restore pins and free unheld slots."""
        if self.rank != 0 or self.ram is None:
            return
        with self._lock:
            for slot in ram_slots:
                if slot is not None:
                    self.ram.unref(slot)
                    self._release_ram(slot)
            for slot in promote_slots:
                if slot is not None:
                    self.ram.unref(slot)
                    self._release_ram(slot)

    def reconstruct_short(self, row, hit_tokens, short_capacity,
                          total_tokens, *, host_blocks=None):
        """Rebuild ``cache.short`` / ``cache.short_index`` for a hit prefix.

        Case A (``hit >= S`` and ``total > S``) reads nothing below the
        short capacity and needs no collective, so it returns 0. Case B
        packs all layers of the first ``short_hit`` tokens into ONE reusable
        host buffer (reading directly from host RAM/disk when ``host_blocks``
        is supplied, avoiding GPU D2H), executes ONE single Gloo
        ``all_gather``, and interleaves per block on GPU via ``self._stage``
        into ``cache.short`` and ``cache.short_index``.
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
        if short_hit % self.block_tokens != 0:
            raise ValueError(
                f"short_hit {short_hit} must be a multiple of block_tokens "
                f"{self.block_tokens}")
        short_blocks = short_hit // self.block_tokens
        dev = self._gpu(self.decoder)
        if (self._short_send_buf is None
                or int(self._short_send_buf.shape[0]) < short_blocks):
            cap_blocks = max(short_blocks, S // self.block_tokens)
            self._short_send_buf = _pinned_empty(cap_blocks, self.block_bytes)
            self._short_recv_bufs = [
                _pinned_empty(cap_blocks, self.block_bytes)
                for _ in range(self.world)
            ]
        send_view = self._short_send_buf[:short_blocks]
        if host_blocks is not None and len(host_blocks) >= short_blocks:
            for b in range(short_blocks):
                send_view[b].copy_(host_blocks[b])
        else:
            # Tier-1 or standalone call: pack owned blocks once GPU -> host.
            base = self.cache.base_of(row)
            main = torch.cuda.current_stream(dev)
            ev_in = torch.cuda.Event()
            ev_in.record(main)
            with torch.cuda.stream(self._copy_stream):
                self._copy_stream.wait_event(ev_in)
                for b0 in range(0, short_blocks, STAGE_BLOCKS):
                    k = min(STAGE_BLOCKS, short_blocks - b0)
                    self._pack_staging(k, base, b0 * self.local_slots_per_block)
                    send_view[b0:b0 + k].copy_(
                        self._stage[:k], non_blocking=True)
            ev_d2h = torch.cuda.Event()
            ev_d2h.record(self._copy_stream)
            ev_d2h.synchronize()

        if self.world > 1 and self.dist is not None:
            recv_views = [buf[:short_blocks] for buf in self._short_recv_bufs]
            self.dist.all_gather(recv_views, send_view)
        else:
            recv_views = [send_view]

        # Interleave each block on GPU via self._stage[:world] into short KV.
        L = self.local_slots_per_block
        B = self.block_tokens
        rec_region, idx_region = self._regions()
        idx_off0 = len(self.record_layers) * rec_region
        dim_bytes = self.index_head_dim * self.index_dtype.itemsize
        main = torch.cuda.current_stream(dev)
        with torch.cuda.stream(self._copy_stream):
            for b in range(short_blocks):
                for r in range(self.world):
                    self._stage[r].copy_(recv_views[r][b], non_blocking=True)
                dst0 = row * S + b * B
                dst1 = dst0 + B
                for li, layer in enumerate(self.record_layers):
                    off = li * rec_region
                    src = (self._stage[:self.world, off:off + rec_region]
                           .view(self.world, L, self.latent_record_bytes)
                           .permute(1, 0, 2)
                           .reshape(B, self.latent_record_bytes))
                    self.cache.short[layer].view(
                        -1, self.latent_record_bytes
                    )[dst0:dst1].copy_(src)
                for oi, owner in enumerate(self.index_layers):
                    off = idx_off0 + oi * idx_region
                    src_u8 = (self._stage[:self.world, off:off + idx_region]
                              .view(self.world, L, dim_bytes)
                              .permute(1, 0, 2)
                              .reshape(B, dim_bytes))
                    self.cache.short_index[owner][dst0:dst1].view(
                        torch.uint8).copy_(src_u8)
        ev_done = torch.cuda.Event()
        ev_done.record(self._copy_stream)
        main.wait_event(ev_done)
        ev_done.synchronize()
        return short_hit

    # -- save ----------------------------------------------------------------------

    def save_rank(self, decoder, row, save_plan):
        """Pack committed blocks GPU -> staging -> pinned RAM on the copy stream.

        Always drains ``evict_ops`` even when ``blocks == 0``. Packs exact
        GPU row-block indices from ``save_plan['row_blocks']`` in contiguous
        runs of up to ``STAGE_BLOCKS``, synchronizes D2H before returning or
        enqueuing write-behind disk spills, and releases all in-flight RAM
        pins cleanly in a ``finally`` block.
        """
        _assert_not_overlapped("save_rank")
        # Drain planned eviction spills unconditionally (even when blocks == 0).
        self._enqueue_evicts(save_plan)
        blocks = int(save_plan.get("blocks", 0))
        ram_slots = list(save_plan.get("ram_slots") or ())
        if blocks <= 0 or not self.enabled or self._need_absorb():
            if self.rank == 0 and self.ram is not None and ram_slots:
                with self._lock:
                    for slot in ram_slots:
                        self.ram.unref(slot)
                        self._release_ram(slot)
            return 0
        row_blocks = list(save_plan.get("row_blocks") or ())
        if not row_blocks:
            start = int(save_plan.get("block_start", 0))
            row_blocks = list(range(start, start + blocks))
        keys = [bytes.fromhex(k) for k in save_plan.get("block_keys", ())]
        spill = list(save_plan.get("disk_spill", ()))
        spill_disk = list(save_plan.get("spill_disk_slots", ()))
        base = self.cache.base_of(row)
        dev = self._gpu(decoder)
        try:
            # Group (plan_idx, row_block) into contiguous runs <= STAGE_BLOCKS.
            runs = []
            idx = 0
            while idx < blocks:
                rb0 = int(row_blocks[idx])
                k = 1
                while (idx + k < blocks and k < STAGE_BLOCKS
                       and int(row_blocks[idx + k]) == rb0 + k):
                    k += 1
                runs.append((idx, rb0, k))
                idx += k

            main = torch.cuda.current_stream(dev)
            ev_in = torch.cuda.Event()
            ev_in.record(main)
            with torch.cuda.stream(self._copy_stream):
                self._copy_stream.wait_event(ev_in)
                for p0, rb0, k in runs:
                    self._pack_staging(k, base,
                                       rb0 * self.local_slots_per_block)
                    for j in range(k):
                        self.ram.slot_view(ram_slots[p0 + j]).copy_(
                            self._stage[j], non_blocking=True)
            ev_done = torch.cuda.Event()
            ev_done.record(self._copy_stream)
            ev_done.synchronize()  # D2H complete before spill or release

            if self._writer is not None and spill:
                spill_map = dict(zip(spill, spill_disk))
                for p_idx in range(blocks):
                    slot = ram_slots[p_idx]
                    dslot = spill_map.get(slot)
                    if dslot is None:
                        continue
                    kbytes = keys[p_idx] if p_idx < len(keys) else b""
                    on_done = (self._spill_done_cb(slot, int(dslot), kbytes)
                               if self.rank == 0 else None)
                    self._writer.enqueue(slot, int(dslot), kbytes,
                                         on_done=on_done, already_refed=False)
            self.tokens_saved += blocks * self.block_tokens
            return blocks * self.block_tokens
        finally:
            if self.rank == 0 and self.ram is not None:
                with self._lock:
                    for slot in ram_slots:
                        self.ram.unref(slot)  # packed: no longer in-flight
                        self._release_ram(slot)

    # -- Tier 1 bookkeeping (serve layer calls these around BatchLoop) -------------

    def mark_tier1(self, row, block_keys, n_blocks):
        """Rank 0: record that warm idle GPU ``row`` holds ``n_blocks`` keys."""
        if self.rank != 0 or not self.enabled:
            return
        with self._lock:
            for key in block_keys[:n_blocks]:
                kbytes = bytes(key)
                entry = self.index.get(kbytes)
                if entry is None:
                    entry = _Entry()
                    entry._key = kbytes
                    self.index[kbytes] = entry
                entry.tier1_row = int(row)
                self._touch(entry, kbytes)

    def drop_tier1(self, row):
        """Rank 0: forget Tier-1 rows (the GPU copy is gone; tiers 2/3 stay)."""
        if self.rank != 0:
            return
        with self._lock:
            for key, entry in list(self.index.items()):
                if entry.tier1_row == int(row):
                    entry.tier1_row = None
                    if (entry.ram_slot is None and entry.disk_slot is None
                            and not entry.spilling):
                        self.index.pop(key, None)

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

    def flush_and_close(self, timeout=35.0):
        """Drain the write-behind queue (<= 40 s for docker stop -t 60) and
        persist the manifests atomically."""
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            self._writer.wait_idle(timeout=float(timeout))
            self._writer.drain(timeout=5.0)
        with self._lock:
            if self.disk is not None:
                entries = {k.hex(): e.disk_slot
                           for k, e in self.index.items()
                           if e.disk_slot is not None and not e.spilling} \
                    if self.rank == 0 else (self._disk_manifest_seed or {})
                self.disk.save_manifest(entries)
        if self.disk is not None:
            self.disk.close()
        if self.ram is not None:
            self.ram.close()
        self._short_send_buf = None
        self._short_recv_bufs = None
