#!/usr/bin/env bash
# Hy4-preview NVFP4 `smart` (:8001) — FLARE-engine TP8+CP8 world 8, switches B+D.
#
# Package: /opt/models/Hy4-nvfp4-w4a16-mse-gpu (W13 fused export, 88 shards,
#   export_report byte_verified) mounted /model:ro.
# Engine: ignition Hy4 recipe construct_rank + PcieDcpTransport (w14 bring-up
#   path), fused 656-byte FP8 record cache (M2), post-capture `Allocate cache`
#   line (P5 gate); MTP off. Serve runner: /opt/h4/h4_serve.py
#   (--host 0.0.0.0 --port 8001 --served-model-name smart — the argv is what
#   the command-app telemetry greps).
# Runtime: local/flare:rt-h4-cp8-<sha>, pinned by docker ID in THIS launcher.
# GPU selection: switch port + PCI bus only (GPU_BUS_MAP), fail-closed; the
#   8 serving cards are switches B and D. The off-switch spare 0000:11:00.0 is
#   campaign-work resource and is NEVER selected here (owner 2026-11-15).
# Docker transport: one `--device nvidia.com/gpu=<uuid>` per card (docker
#   29.1.3 fix — never the multi-UUID --gpus device=<list> form).
# Port: 8001 — the `smart` role port (alias-port convention). No env file.
# 2026-11-15 CREATED (initial bring-up). Rollback: rm /etc/systemd/system/h4.service
#   && docker rm -f h4 — h4 owns the `smart` role while it runs; the previous
#   `smart` holder (glm53) is restored by systemctl start glm53.
#
# Usage: start-h4.sh           start (replaces a stopped container of the same name)
#        start-h4.sh --check   verify pins without starting anything
set -euo pipefail

NAME="${NAME:-h4}"
PORT="${LLM_PORT:-8001}"
TP=8
IMAGE="${IMAGE:-local/flare:rt-h4-cp8-perf-cand19}"
IMAGE_SHA="${IMAGE_SHA:-sha256:534e7142cc86582f29c1a8edb88129ef9480c7e5607d03c0418edb09ecb3f9b5}"
PKG_LINK="${PKG_DIR:-/opt/models/Hy4-official-nvfp4-w4a16-gptq-q4}"   # pinned 2026-11-20: official Q4 GPTQ (hs_d20_mix, hash 378f1e59)
SERVED_NAME="${SERVED_NAME:-smart}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
STATE_HOST="${STATE_HOST:-/opt/h4/state}"
BOOTLOG_DIR="${BOOTLOG_DIR:-/opt/h4/bootlogs}"
PREFIX_CACHE_HOST="${PREFIX_CACHE_HOST:-/core/h4-prefix-cache}"
HEALTHCHECK_SRC="/opt/h4/healthcheck-src.sh"
SECCOMP_PROFILE="${SECCOMP_PROFILE:-/opt/mimo-pro/flare-bd/seccomp-io-uring.json}"
TORCHRUN_PORT="${TORCHRUN_PORT:-29855}"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

# ── Image identity guard (the tag moves; the ID is the pin) ─────────────────
[ -n "$IMAGE_SHA" ] || { echo "FATAL: IMAGE_SHA not set" >&2; exit 1; }
actual="$(docker inspect --format '{{.Id}}' "$IMAGE" 2>/dev/null || true)"
[ "$actual" = "$IMAGE_SHA" ] || { echo "FATAL: $IMAGE resolves to '$actual', expected $IMAGE_SHA" >&2; exit 1; }
[ -f "$SECCOMP_PROFILE" ] || { echo "FATAL: seccomp profile $SECCOMP_PROFILE missing" >&2; exit 1; }

# ── Package guard (the W13 fused export) ────────────────────────────────────
PKG_DIR="$(readlink -f "$PKG_LINK")"
[ -d "$PKG_DIR" ] || { echo "FATAL: package dir $PKG_LINK -> '$PKG_DIR' missing" >&2; exit 1; }
for f in config.json export_report.json model.safetensors.index.json chat_template.jinja tokenizer.json; do
  [ -f "$PKG_DIR/$f" ] || { echo "FATAL: package file $f missing under $PKG_DIR" >&2; exit 1; }
done
n_shards=$(find "$PKG_DIR" -maxdepth 1 -name 'model-*.safetensors' | wc -l)
[ "$n_shards" -eq 88 ] || { echo "FATAL: package shard drift: $n_shards/88 model-*.safetensors" >&2; exit 1; }
byte_verified="$(python3 -c "import json;print(json.load(open('$PKG_DIR/export_report.json')).get('byte_verified'))")"
[ "$byte_verified" = "True" ] || { echo "FATAL: export_report byte_verified=$byte_verified (want True)" >&2; exit 1; }

# Package drive link guard (Gen1 mis-train class: boots at 0.9 GB/s instead of 9).
pkg_src="$(findmnt -no SOURCE /opt/models 2>/dev/null || true)"
pkg_disk="$(lsblk -no PKNAME "$pkg_src" 2>/dev/null | head -1 | tr -d ' ')"
pkg_ctrl="$(sed -E 's/^(nvme[0-9]+)n[0-9]+$/\1/' <<<"$pkg_disk")"
pkg_pci="$(readlink -f "/sys/class/nvme/$pkg_ctrl/device" 2>/dev/null || true)"
if [ -r "$pkg_pci/current_link_speed" ] && [ -r "$pkg_pci/max_link_speed" ]; then
  pkg_cur="$(awk '{print $1}' "$pkg_pci/current_link_speed")"; pkg_max="$(awk '{print $1}' "$pkg_pci/max_link_speed")"
  if awk -v c="$pkg_cur" 'BEGIN{exit !(c+0 < 16.0)}'; then
    echo "FATAL: /opt/models drive link ${pkg_cur} GT/s below Gen4 16.0 GT/s floor (max ${pkg_max})" >&2; exit 1
  elif awk -v c="$pkg_cur" -v m="$pkg_max" 'BEGIN{exit !(c+0 < m+0)}'; then
    echo "WARN: /opt/models drive link ${pkg_cur} GT/s below drive max ${pkg_max} GT/s (continuing at >= Gen4)" >&2
  fi
else
  echo "FATAL: cannot read the /opt/models drive link speed" >&2; exit 1
fi

# Prefix-cache NVMe link guard (mirrors /opt/models guard, floor Gen4 16.0 GT/s).
pc_src="$(findmnt -T "$PREFIX_CACHE_HOST" -no SOURCE 2>/dev/null || findmnt -no SOURCE /core 2>/dev/null || true)"
pc_disk="$(lsblk -no PKNAME "$pc_src" 2>/dev/null | head -1 | tr -d ' ')"
[ -n "$pc_disk" ] || pc_disk="$(basename "$pc_src")"
pc_ctrl="$(sed -E 's/^(nvme[0-9]+)n[0-9]+(p[0-9]+)?$/\1/' <<<"$pc_disk")"
pc_pci="$(readlink -f "/sys/class/nvme/$pc_ctrl/device" 2>/dev/null || true)"
if [ -r "$pc_pci/current_link_speed" ] && [ -r "$pc_pci/max_link_speed" ]; then
  pc_cur="$(awk '{print $1}' "$pc_pci/current_link_speed")"; pc_max="$(awk '{print $1}' "$pc_pci/max_link_speed")"
  if awk -v c="$pc_cur" 'BEGIN{exit !(c+0 < 16.0)}'; then
    echo "FATAL: prefix-cache drive ($pc_src) link ${pc_cur} GT/s below Gen4 16.0 GT/s floor (max ${pc_max})" >&2; exit 1
  elif awk -v c="$pc_cur" -v m="$pc_max" 'BEGIN{exit !(c+0 < m+0)}'; then
    echo "WARN: prefix-cache drive ($pc_src) link ${pc_cur} GT/s below drive max ${pc_max} GT/s (continuing at >= Gen4)" >&2
  fi
else
  echo "FATAL: cannot read prefix-cache drive link speed for $PREFIX_CACHE_HOST ($pc_src)" >&2; exit 1
fi

# ── GPU selection: switch port + PCI bus, fail-closed (8 cards, B+D) ────────
# The physical pins are the only constants; a missing/moved port aborts.
GPU_BUS_MAP="
00000000:83:00.0 SwB-B1-2
00000000:84:00.0 SwB-B3-4
00000000:85:00.0 SwB-B5-6
00000000:86:00.0 SwB-B7-8
00000000:F3:00.0 SwD-D1-2
00000000:F4:00.0 SwD-D3-4
00000000:F6:00.0 SwD-D7-8
00000000:F7:00.0 SwD-D9-10
"
GPU_RC=0
GPU_LIST="$(GPU_BUS_MAP="$GPU_BUS_MAP" /usr/bin/python3 - <<'PY'
import os, subprocess, sys
norm = lambda b: ":".join(p.lstrip("0") or "0" for p in b.strip().lower().split(":")).upper()
raw = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,uuid", "--format=csv,noheader"],
                     capture_output=True, text=True, check=True).stdout
by_bus = {}
for line in raw.splitlines():
    bus, uuid = (x.strip() for x in line.split(",", 1))
    by_bus[norm(bus)] = uuid
out = []
for line in os.environ["GPU_BUS_MAP"].strip().splitlines():
    bus, label = line.split()
    key = norm(bus)
    if key not in by_bus or not by_bus[key].startswith("GPU-"):
        print(f"FATAL: no device at switch port {label} (bus {bus}) — moved or empty", file=sys.stderr)
        sys.exit(2)
    print(f"  {label:11s} bus {bus:15s} -> {by_bus[key]}", file=sys.stderr)
    out.append(by_bus[key])
print(",".join(out))
PY
)" || GPU_RC=$?
if [ "$GPU_RC" -ne 0 ]; then
  echo "FATAL: GPU pinning failed (rc=$GPU_RC) — a switch port is empty or moved" >&2; exit 1
fi
n=$(awk -F, '{print NF}' <<<"$GPU_LIST")
[ "$n" -eq "$TP" ] || { echo "FATAL: resolved $n/$TP switch ports" >&2; exit 1; }

# ── NUMA: resolve each pinned BDF's node live; bind CPU+memory to the union ──
BDFS=(83:00.0 84:00.0 85:00.0 86:00.0 F3:00.0 F4:00.0 F6:00.0 F7:00.0)
nodes="$(for bdf in "${BDFS[@]}"; do cat "/sys/bus/pci/devices/0000:${bdf,,}/numa_node" 2>/dev/null; done | sort -un | grep -v '^-1$' || true)"
CPUSET=""; CPUSMETS=""
if [ -n "$nodes" ]; then
  CPUSMETS="$(paste -sd, <<<"$nodes")"
  for nnode in $nodes; do
    cl="$(cat "/sys/devices/system/node/node${nnode}/cpulist")"
    CPUSET="${CPUSET:+$CPUSET,}$cl"
  done
fi
if [ -z "$CPUSET" ]; then CPUSET="56-111,168-223"; CPUSMETS="1"; fi

if [ "$CHECK_ONLY" = "1" ]; then
  echo "CHECK OK: image $IMAGE_SHA, package $PKG_DIR ($n_shards shards, byte_verified=True)" >&2
  echo "CHECK OK: 8 switch ports resolved (B+D rank order), cpuset-cpus $CPUSET cpuset-mems $CPUSMETS" >&2
  echo "CHECK OK: would run torchrun 8x h4_serve.py --host 0.0.0.0 --port $PORT --served-model-name $SERVED_NAME --max-concurrency $MAX_CONCURRENCY on :$PORT (nothing started)" >&2
  exit 0
fi

echo "[pin] switch ports B+D -> UUIDs:" >&2
tr ',' '\n' <<<"$GPU_LIST" | sed 's/^/  /' >&2
echo "[numa] cpuset-cpus=$CPUSET cpuset-mems=$CPUSMETS (live union of the pinned cards' nodes)" >&2

# ── Adopt-if-healthy (a manual boot is adopted, not reloaded) ───────────────
if [ "$(docker inspect -f '{{.State.Running}}' "${NAME}" 2>/dev/null)" = "true" ] \
   && [ "$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/health)" = "200" ]; then
  echo "[adopt] ${NAME} already running and healthy — keeping it"; exit 0
fi

# ── Name + port: fail-closed, no silent takeover ─────────────────────────────
docker rm -f "$NAME" >/dev/null 2>&1 || true
for _i in $(seq 1 24); do
  [ -z "$(docker ps -aq --filter "name=^/${NAME}$")" ] && break
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  sleep 5
done
[ -z "$(docker ps -aq --filter "name=^/${NAME}$")" ] || { echo "FATAL: cannot free container name $NAME" >&2; exit 1; }
if ss -ltn "( sport = :$PORT )" | grep -q ":$PORT"; then
  echo "FATAL: :$PORT is still busy after removing $NAME — refusing to start" >&2; exit 1
fi
ss -ltn "sport = :$TORCHRUN_PORT" | grep -q LISTEN && { echo "FATAL: torchrun port $TORCHRUN_PORT busy" >&2; exit 1; }

mkdir -p "$STATE_HOST" "$BOOTLOG_DIR" "$PREFIX_CACHE_HOST"
chown -R "$(id -u):$(id -g)" "$STATE_HOST" "$BOOTLOG_DIR" "$PREFIX_CACHE_HOST"
HC_RENDERED="$STATE_HOST/healthcheck.sh"
sed "s/@PORT@/$PORT/" "$HEALTHCHECK_SRC" > "$HC_RENDERED"

BOOTLOG="$BOOTLOG_DIR/h4-boot-$(date +%Y%m%d-%H%M%S).log"

# docker 29.1.3 transport: one CDI device request per card — never the
# multi-UUID --gpus device=<list> form. CUDA_VISIBLE_DEVICES carries the same
# UUID list so LOCAL_RANK i maps to the i-th pin in switch order.
DEVICE_ARGS=()
IFS=',' read -ra _uuids <<<"$GPU_LIST"
for u in "${_uuids[@]}"; do DEVICE_ARGS+=(--device "nvidia.com/gpu=$u"); done

# ── Optional teacher-spool mounts (served-KL gates; set SPOOL_DIR /
# SPOOL_CHAT_DIR to host dirs of <lang>_<k>.logp.f32.npy) ─────────────────────
SPOOL_ARGS=()
[ -n "${SPOOL_DIR:-}" ] && SPOOL_ARGS+=(-v "$SPOOL_DIR":/spool:ro)
[ -n "${SPOOL_CHAT_DIR:-}" ] && SPOOL_ARGS+=(-v "$SPOOL_CHAT_DIR":/spool_chat:ro)
A4_ARGS=()
[ -n "${A4_SIDECAR_DIR:-}" ] && A4_ARGS+=(-v "$A4_SIDECAR_DIR":/a4-sidecars:ro)
# With calibrated A4 prefill active, omit expandable_segments (A4 quant temporaries
# over-reserve VA under expandable_segments); keep it for pure A16 unless overridden.
ALLOC_CONF_VAL="${PYTORCH_CUDA_ALLOC_CONF-$([ -n "${HY4_MOE_A4:-}" ] && echo "max_split_size_mb:128,garbage_collection_threshold:0.95" || echo "expandable_segments:True")}"
PC_MODE="${HY4_PREFIX_CACHE:-on}"
PC_RAM_GB="${HY4_PREFIX_CACHE_RAM_GB:-200}"
PC_DISK_GB="${HY4_PREFIX_CACHE_DISK_GB:-200}"
PC_DIR="${HY4_PREFIX_CACHE_DIR:-/prefix-cache}"
PC_BLOCK_TOKENS="${HY4_PREFIX_CACHE_BLOCK_TOKENS:-1024}"
PC_CLI_ARGS=(--prefix-cache "$PC_MODE")
if [ "$PC_MODE" = "on" ]; then
  PC_CLI_ARGS+=(--prefix-cache-ram-gb "$PC_RAM_GB" --prefix-cache-disk-gb "$PC_DISK_GB" --prefix-cache-dir "$PC_DIR" --prefix-cache-block-tokens "$PC_BLOCK_TOKENS")
fi
ALLOC_CONF_ARGS=()
[ -n "$ALLOC_CONF_VAL" ] && ALLOC_CONF_ARGS+=(-e "PYTORCH_CUDA_ALLOC_CONF=$ALLOC_CONF_VAL")

docker run -d --name "$NAME" --network host --init --cap-add SYS_PTRACE \
  --user "$(id -u):$(id -g)" \
  --cpuset-cpus "$CPUSET" \
  --cpuset-mems "$CPUSMETS" \
  "${DEVICE_ARGS[@]}" \
  --security-opt seccomp="$SECCOMP_PROFILE" \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=1048576:1048576 \
  --health-cmd="bash /healthcheck.sh" \
  --health-start-period=2400s \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_VISIBLE_DEVICES="$GPU_LIST" \
  "${ALLOC_CONF_ARGS[@]}" \
  -e M_MODEL_LABEL=Hy4 \
  -e HY4_SELECTION_AUDIT="${HY4_SELECTION_AUDIT:-}" \
  -e HY4_FINITE_WATCH="${HY4_FINITE_WATCH:-}" \
  -e HY4_SCORE_WIRE_AUDIT="${HY4_SCORE_WIRE_AUDIT:-}" \
  -e HY4_AR_AUDIT="${HY4_AR_AUDIT:-}" \
  -e HY4_CE_AUDIT="${HY4_CE_AUDIT:-}" \
  -e HY4_LANE_AUDIT="${HY4_LANE_AUDIT:-}" \
  -e HY4_LANE_AUDIT_EVERY="${HY4_LANE_AUDIT_EVERY:-}" \
  -e HY4_HANGWATCH_S="${HY4_HANGWATCH_S:-}" \
  -e HY4_TRACE="${HY4_TRACE:-}" \
  -e HY4_AB_FILE="${HY4_AB_FILE:-/state/hy4-ab.json}" \
  -e HY4_IHC="${HY4_IHC:-tuned}" \
  -e HY4_FUSED_ROPE="${HY4_FUSED_ROPE:-on}" \
  -e HY4_FUSED_MERGE="${HY4_FUSED_MERGE:-on}" \
  -e HY4_HOST_TRIM="${HY4_HOST_TRIM:-on}" \
  -e HY4_BATCHED_WAITS="${HY4_BATCHED_WAITS:-off}" \
  -e HY4_OVERLAP_ORDER="${HY4_OVERLAP_ORDER:-alternate}" \
  -e HY4_GRAPH_MOE="${HY4_GRAPH_MOE:-off}" \
  -e HY4_CE_PRIORITY="${HY4_CE_PRIORITY:-high}" \
  -e HY4_COMM_TOKEN="${HY4_COMM_TOKEN:-}" \
  -e HY4_PLAIN_SYNC_CENSUS="${HY4_PLAIN_SYNC_CENSUS:-}" \
  -e HY4_SYNC_FREE="${HY4_SYNC_FREE:-on}" \
  -e HY4_DECODE_GRAPH="${HY4_DECODE_GRAPH:-on}" \
  -e HY4_IHC_SPLIT="${HY4_IHC_SPLIT:-on}" \
  -e HY4_SEL_FUSED="${HY4_SEL_FUSED:-on}" \
  -e HY4_ROOT_LOGITS="${HY4_ROOT_LOGITS:-on}" \
  -e HY4_ROUTE_FUSED="${HY4_ROUTE_FUSED:-on}" \
  -e HY4_MOE_DECODE="${HY4_MOE_DECODE:-on}" \
  -e HY4_PREFILL_GRAPH="${HY4_PREFILL_GRAPH:-on}" \
  -e HY4_WIRE="${HY4_WIRE:-bf16}" \
  -e HY4_MTP="${HY4_MTP:-1}" \
  -e HY4_VISION="${HY4_VISION:-1}" \
  -e HY4_VISION_MAX_IMAGES="${HY4_VISION_MAX_IMAGES:-32}" \
  -e HY4_VISION_MAX_PIXELS="${HY4_VISION_MAX_PIXELS:-4194304}" \
  -e HY4_VISION_REQUEST_MAX_PIXELS="${HY4_VISION_REQUEST_MAX_PIXELS:-33554432}" \
  -e HY4_VISION_ALLOW_URLS="${HY4_VISION_ALLOW_URLS:-1}" \
  -e HY4_SPEC="${HY4_SPEC:-on}" \
  -e HY4_SPEC_K="${HY4_SPEC_K:-5}" \
  -e HY4_SPEC_DECODE_ROWS="${HY4_SPEC_DECODE_ROWS:-1}" \
  -e HY4_SPEC_SAMPLE="${HY4_SPEC_SAMPLE:-on}" \
  -e HY4_W8="${HY4_W8:-0}" \
  -e HY4_HEAD_BF16="${HY4_HEAD_BF16:-1}" \
  -e HY4_SPEC_FILTER="${HY4_SPEC_FILTER:-on}" \
  -e HY4_ABSORB_OUT="${HY4_ABSORB_OUT:-direct}" \
  -e HY4_IHC_ROWS="${HY4_IHC_ROWS:-8}" \
  -e HY4_IHC_FUSE="${HY4_IHC_FUSE:-on}" \
  -e HY4_DIET_INDEX="${HY4_DIET_INDEX:-on}" \
  -e HY4_DIET_GLUE="${HY4_DIET_GLUE:-on}" \
  -e HY4_DIET_ABSORB="${HY4_DIET_ABSORB:-on}" \
  -e HY4_RMS_TREE="${HY4_RMS_TREE:-on}" \
  -e HY4_DIET2="${HY4_DIET2:-on}" \
  -e HY4_EXPAND_BF16="${HY4_EXPAND_BF16:-off}" \
  -e HY4_DIET3="${HY4_DIET3:-on}" \
  -e HY4_EXPAND_GATE="${HY4_EXPAND_GATE:-on}" \
  -e HY4_INDEX_FUSE="${HY4_INDEX_FUSE:-on}" \
  -e HY4_ROUTER_MM="${HY4_ROUTER_MM:-prefill_bf16}" \
  -e HY4_HEAD_FP32_DROP="${HY4_HEAD_FP32_DROP:-1}" \
  -e HY4_ABSORB_ROWS="${HY4_ABSORB_ROWS:-1024}" \
  -e HY4_GPU_SAMPLER="${HY4_GPU_SAMPLER:-1}" \
  -e HY4_AB_MLP_GRAPHS="${HY4_AB_MLP_GRAPHS:-}" \
  -e HY4_DECODE_AUTOTUNE="${HY4_DECODE_AUTOTUNE:-0}" \
  -e HY4_MOE_DECODE_OP="${HY4_MOE_DECODE_OP:-1,4,8,16,32}" \
  -e HY4_BATCH_EXTRA="${HY4_BATCH_EXTRA:-6,12,16}" \
  -e HY4_BSPEC_MULTI_CAP="${HY4_BSPEC_MULTI_CAP:-16}" \
  -e HY4_BSPEC_MULTI_KMAX="${HY4_BSPEC_MULTI_KMAX:-3}" \
  -e HY4_SOLO_BSPEC="${HY4_SOLO_BSPEC:-1}" \
  -e HY4_PREFILL_EVERY="${HY4_PREFILL_EVERY:-8}" \
  -e HY4_GRAPH_KEEP="${HY4_GRAPH_KEEP:-256}" \
  -e HY4_SHORT_KV="${HY4_SHORT_KV:-on}" \
  -e HY4_SHORT_KV_POSITIONS="${HY4_SHORT_KV_POSITIONS:-8192}" \
  -e HY4_RMS_ROWS="${HY4_RMS_ROWS:-on}" \
  -e HY4_SHORT_MEMO="${HY4_SHORT_MEMO:-on}" \
  -e HY4_KEPT_ROWS="${HY4_KEPT_ROWS:-on}" \
  -e HY4_IHC_SMALL="${HY4_IHC_SMALL:-on}" \
  -e HY4_BIG_ROW="${HY4_BIG_ROW:-1048576}" \
  -e HY4_DYN_EXTENTS="${HY4_DYN_EXTENTS:-on}" \
  -e HY4_MOE_DECODE_ENV="${HY4_MOE_DECODE_ENV:-}" \
  -e HY4_MOE_A4="${HY4_MOE_A4:-}" \
  -e HY4_MOE_A4_MIN_ROWS="${HY4_MOE_A4_MIN_ROWS:-}" \
  -e B12X_W4A16_A4_PREFILL_TERMS="${B12X_W4A16_A4_PREFILL_TERMS:-}" \
  -e HY4_MOE_DECODE_ENV_ALT="${HY4_MOE_DECODE_ENV_ALT:-}" \
  -e HY4_DECODE_GRAPH_PREWARM="${HY4_DECODE_GRAPH_PREWARM:-}" \
  -e HY4_DEV_EXEC="${HY4_DEV_EXEC:-}" \
  -e HY4_TORCH_PROFILE="${HY4_TORCH_PROFILE:-}" \
  -e HY4_TORCH_PROFILE_MIN_NEW="${HY4_TORCH_PROFILE_MIN_NEW:-}" \
  -e HY4_STATE_CENSUS="${HY4_STATE_CENSUS:-}" \
  -e HY4_OVERLAP_SYNC_GUARD="${HY4_OVERLAP_SYNC_GUARD:-}" \
  -e HY4_OVERLAP_COMM_TOKEN="${HY4_OVERLAP_COMM_TOKEN:-}" \
  -e HY4_OVERLAP_CE_SCORES="${HY4_OVERLAP_CE_SCORES:-}" \
  -e HY4_OVERLAP_EXCLUSIVE_MOE="${HY4_OVERLAP_EXCLUSIVE_MOE:-}" \
  -e HY4_OVERLAP_VERIFY="${HY4_OVERLAP_VERIFY:-}" \
  -e HY4_OVERLAP_GATE="${HY4_OVERLAP_GATE:-kv}" \
  -e HY4_L2_PREFETCH="${HY4_L2_PREFETCH:-on}" \
  -e HY4_L2_PREFETCH_CTAS="${HY4_L2_PREFETCH_CTAS:-96}" \
  -e HY4_BF16_PACK_FUSE="${HY4_BF16_PACK_FUSE:-off}" \
  -e HY4_SINK_EXPAND_FUSE="${HY4_SINK_EXPAND_FUSE:-on}" \
  -e HY4_PREFILL_SHORT_KV="${HY4_PREFILL_SHORT_KV:-on}" \
  -e HY4_PREFILL_INDEX_FUSE="${HY4_PREFILL_INDEX_FUSE:-on}" \
  -e HY4_FAST_TOPK="${HY4_FAST_TOPK:-on}" \
  -e HY4_ABSORB_ROPE_FUSE="${HY4_ABSORB_ROPE_FUSE:-on}" \
  -e HY4_DUAL_MOE_TC="${HY4_DUAL_MOE_TC:-on}" \
  -e HY4_TC_GEMV="${HY4_TC_GEMV:-on}" \
  -e B12X_W4A16_STABLE_ROUTE_PACK="${B12X_W4A16_STABLE_ROUTE_PACK:-1}" \
  -e B12X_W4A16_COOP_RESERVE_SMS="${B12X_W4A16_COOP_RESERVE_SMS:-2}" \
  -e B12X_W4A16_SMALL_M_SPLITK="${B12X_W4A16_SMALL_M_SPLITK:-1}" \
  -e B12X_W4A16_PIPELINE_STAGES_PIN="${B12X_W4A16_PIPELINE_STAGES_PIN:-3}" \
  -e B12X_PCIE_DMA_FP8="${B12X_PCIE_DMA_FP8:-}" \
  -e B12X_PCIE_DMA_SINGLE_CTA_WAITS="${B12X_PCIE_DMA_SINGLE_CTA_WAITS:-1}" \
  -e HY4_OVERLAP_ADMISSION_UNSAFE="${HY4_OVERLAP_ADMISSION_UNSAFE:-}" \
  -e HY4_PREFIX_CACHE="$PC_MODE" \
  -e HY4_PREFIX_CACHE_RAM_GB="$PC_RAM_GB" \
  -e HY4_PREFIX_CACHE_DISK_GB="$PC_DISK_GB" \
  -e HY4_PREFIX_CACHE_DIR="$PC_DIR" \
  -e HY4_PREFIX_CACHE_BLOCK_TOKENS="$PC_BLOCK_TOKENS" \
  "${SPOOL_ARGS[@]}" \
  "${A4_ARGS[@]}" \
  -v "$PKG_DIR":/model:ro \
  -v "$STATE_HOST":/state \
  -v "$PREFIX_CACHE_HOST":/prefix-cache \
  -v "$HC_RENDERED":/healthcheck.sh:ro \
  -e HY4_GRAPH_RESERVE_MB="${HY4_GRAPH_RESERVE_MB:-2048}" \
  -e HY4_SCORE_RELAY="${HY4_SCORE_RELAY:-on}" \
  -e HY4_ABSORB_PACK_FUSE="${HY4_ABSORB_PACK_FUSE:-on}" \
  -e HY4_LSE_FUSE="${HY4_LSE_FUSE:-on}" \
  -e B12X_PCIE_DMA_SYNC_TRIM="${B12X_PCIE_DMA_SYNC_TRIM:-0}" \
  -e B12X_PCIE_DMA_REPLAY_BIND="${B12X_PCIE_DMA_REPLAY_BIND:-1}" \
  -e B12X_W4A16_CSF_MIN_TOKENS="${B12X_W4A16_CSF_MIN_TOKENS:-64}" \
  -e B12X_CSF_GROUPS_PER_TASK="${B12X_CSF_GROUPS_PER_TASK:-8}" \
  -e B12X_W4A16_NATIVE_BF16_DEQUANT="${B12X_W4A16_NATIVE_BF16_DEQUANT:-0}" \
  -e B12X_W4A16_CSF_PREAMBLE="${B12X_W4A16_CSF_PREAMBLE:-0}" \
  -e B12X_TUNE_CACHE_MODE="${B12X_TUNE_CACHE_MODE:-}" \
  -e B12X_TUNE_CACHE_DIR="${B12X_TUNE_CACHE_DIR:-}" \
  -e HY4_TUNE_CACHE_FROZEN="${HY4_TUNE_CACHE_FROZEN:-}" \
  "$IMAGE" \
  /opt/flare-local-inference/.venv/bin/python -m torch.distributed.run \
    --nproc_per_node=8 --master_port="$TORCHRUN_PORT" \
    /opt/h4/h4_serve.py \
      --snapshot /model \
      --host 0.0.0.0 --port "$PORT" --served-model-name "$SERVED_NAME" \
      --max-concurrency "$MAX_CONCURRENCY" --rows "${H4_ROWS:-8}" --batch-rows "${H4_BATCH_ROWS:-8}" \
      --max-context "${H4_MAX_CONTEXT:-1048576}" \
      --headroom "${H4_HEADROOM:-4800000000}" \
      --all-reduce-arm "${H4_AR_ARMS:-1-12:rsag@256x32,13-64:rsag@512x64,65-192:twoshot,193-:dma}" \
      --all-reduce-kernel-rows "${H4_AR_KERNEL_ROWS:-192}" \
      --lse-transport ce-relay --gather-transport ce-relay \
      --selection-wire dcp \
      --scores-relay "${H4_SCORES_RELAY:-1}" \
      --partial-wire expanded \
      --overlap 1 --profile-phases 0 --chunk "${H4_CHUNK:-2048}" --dma-replay "${H4_DMA_REPLAY:-1}" \
      ${HY4_CSF:+--expert-scale-compression "$HY4_CSF"} \
      "${PC_CLI_ARGS[@]}" \
      --profile-steps 64
# Keep the container log (lost with the container otherwise). Background only
# the follower: backgrounding the whole list forks a subshell that keeps the
# caller's stdout open until the container exits.
nohup docker logs -f "$NAME" > "$BOOTLOG" 2>&1 < /dev/null &
echo "bootlog: $BOOTLOG" >&2
exit 0
