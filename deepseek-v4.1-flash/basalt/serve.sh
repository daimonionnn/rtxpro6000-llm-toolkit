#!/usr/bin/env bash
# Start DeepSeek-V4.1-Flash (1017, or 1214 for the 1214-* variants) on Basalt (https://github.com/jesdga95/basalt, MIT; a Strata fork for
# Blackwell sm_120) on one RTX PRO 6000, in the background, behind Basalt's OpenAI/Anthropic API server.
#
#   ./serve.sh ud-iq2xxs          the official Basalt pack DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt
#                                 (285 GB: Unsloth UD-IQ2_XXS experts, IQ4_NL Engram, DSpark drafter, vision projector)
#   ./serve.sh ud-iq2xxs-vision   the same with image input (--vision dynamic: encoded inside the engine,
#                                 no VRAM held at rest; a picture borrows expert slots and gives them back)
#   ./serve.sh ud-q2kxl[-vision]  a pack converted here from Unsloth's UD-Q2_K_XL GGUF (344 GB: IQ2/IQ3 and MXFP4
#                                 experts, Q5_K Engram, the release's DSpark drafter and vision projector; no published pack)
#   ./serve.sh 1214-ud-q2kxl[-vision]
#                                 the same conversion from Unsloth's DeepSeek-V4.1-Flash-1214 GGUF (the December checkpoint)
#   ./serve.sh 1214-ud-iq1m[-vision]
#                                 Basalt's official 1214 UD-IQ1_M pack (260 GB, IQ4_NL Engram)
#   ./serve.sh 1214-abl-mix256g[-vision]
#                                 disillusioned's abliterated 1214 Mix-256G pack (347 GB, OrcaRouter's abliterated
#                                 GGUF: IQ2_S/IQ3_XXS/IQ3_S/MXFP4 experts, IQ4_NL Engram); DSpark and vision added here;
#                                 deleted 2027-01-02
#   ./serve.sh 1214-abl-ud-q2kxl[-vision]
#                                 huihui-ai's abliterated 1214 UD-Q2_K_XL (344 GB, converted here): Unsloth's quant
#                                 with layers 8-28 edited, experts untouched
#   ./serve.sh nvfp4[-vision]     the official NVFP4 pack (428 GB): NVIDIA's NVFP4 experts (about the release's own
#                                 4-bit precision), Q8_0 projections, MXFP4 Engram; needs most of the RAM
#   ./serve.sh uncensored-ud-iq2xxs[-vision]
#                                 klee100's drop-in copy of that pack with dealignai's refusal-direction edit
#                                 (54 tensors in layers 10-36; experts, Engram, drafter and vision unchanged)
#   (serve-*-{128k,256k}.sh set CTX)
#   ../native/stop.sh             stops it (shared with the other DeepSeek profiles)
#
# Basalt keeps the dense weights and the most-routed experts in VRAM, the rest in page-locked RAM, and reads
# the Engram table from the pack by row (no RAM of its own). Everything is in one .basalt file.
#
# Environment (all optional):
#   MODEL_DIR     folder with the .basalt pack (default ../../models/DeepSeek-V4.1-Flash-1017-Basalt,
#                 for uncensored-* ../../models/DeepSeek-V4.1-Flash-1017-Uncensored-Basalt)
#   BASALT_DIR    Basalt checkout with bin/basalt and .venv/ (default ../../vendor-basalt-0.12.0 since
#                 2027-01-01; the 0.11.0 build stays in ../../vendor-basalt-0.11.0 and 0.6.0 in
#                 ../../vendor-basalt as fallbacks)
#   HOST PORT     bind address and port (default 127.0.0.1 8090)
#   CTX           context tokens: 131072 (default) or 262144; the profile id ends in -128k / -256k
#   KV            KV cache: fp8 (default, rounds as the model's reference) or fp16
#   SPEC          DSpark window cap: empty = Basalt's default (6), 0 = drafter off
#   CPUSET        CPUs for the server and engine (default 0-3,8-23: 4 P-cores + the 16 E-cores of a 270K Plus;
#                 as fast as all 24 cores with Basalt's own 15 workers, ~30 W less CPU power in decode;
#                 "all" = no pinning). Basalt does not pin its workers, so this is what places them.
#   POOL_WORKERS  CPU expert threads (default 19 = the CPUSET's cores minus one for the engine's spinning
#                 host loop; empty with CPUSET=all = Basalt's choice, P-cores minus one plus half the E-cores)
#   EXTRA_ARGS    more engine flags, appended to the serve command line
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
VARIANT="${1:?usage: serve.sh [uncensored-]ud-iq2xxs[-vision] | [1214-]ud-q2kxl[-vision] | 1214-ud-iq1m[-vision] | 1214-abl-mix256g[-vision] | 1214-abl-ud-q2kxl[-vision] | nvfp4[-vision]}"
STATE_DIR="$ROOT/deepseek-v4.1-flash/native"   # one pid file for every DeepSeek profile (stop.sh, status.sh)
PIDFILE="$STATE_DIR/server.pid"
STATE="$STATE_DIR/server.profile"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
CTX="${CTX:-131072}"
KV="${KV:-fp8}"
SPEC="${SPEC:-}"
CPUSET="${CPUSET-0-3,8-23}"
POOL_WORKERS="${POOL_WORKERS-19}"
[ "$CPUSET" = all ] && CPUSET=""
BASALT_DIR="${BASALT_DIR:-$ROOT/vendor-basalt-0.12.0}"
mkdir -p "$ROOT/logs"

case "${VARIANT%-vision}" in
  ud-iq2xxs)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1017-Basalt}/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt" ;;
  ud-q2kxl)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1017-Basalt}/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt" ;;
  1214-ud-q2kxl)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1214-Basalt}/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL.basalt" ;;
  1214-ud-iq1m)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1214-Basalt}/DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt" ;;
  1214-abl-mix256g)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1214-Abliterated-Basalt}/DeepSeek-V4.1-Flash-1214-abliterated-Mix-256G.basalt" ;;
  1214-abl-ud-q2kxl)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1214-Abliterated-Basalt}/Huihui-DeepSeek-V4.1-Flash-1214-abliterated-UD-Q2_K_XL.basalt" ;;
  nvfp4)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1017-Basalt}/DeepSeek-V4.1-Flash-1017-NVFP4.basalt" ;;
  uncensored-ud-iq2xxs)
    PACK="${MODEL_DIR:-$ROOT/models/DeepSeek-V4.1-Flash-1017-Uncensored-Basalt}/DeepSeek-V4.1-Flash-1017-Uncensored-UD-IQ2_XXS.basalt" ;;
  *) echo "unknown variant $VARIANT (ud-iq2xxs, ud-q2kxl, 1214-ud-q2kxl, 1214-ud-iq1m, 1214-abl-mix256g, 1214-abl-ud-q2kxl, uncensored-ud-iq2xxs, nvfp4, each also with -vision)" >&2; exit 2 ;;
esac
PROFILE=deepseek-v4.1-flash-basalt-$VARIANT
case "$CTX" in
  131072|262144) PROFILE="$PROFILE-$((CTX / 1024))k" ;;
  *) echo "CTX must be 131072 or 262144" >&2; exit 2 ;;
esac
VISION=off; [[ "$VARIANT" == *-vision ]] && VISION=dynamic
EXE="$BASALT_DIR/bin/basalt"
PYTHON="$BASALT_DIR/.venv/bin/python"

for f in "$EXE" "$PYTHON"; do
  [ -x "$f" ] || { echo "missing $f; build Basalt as in ../README.md (Basalt)" >&2; exit 2; }
done
# a binary linked against the system CUDA 12 runtime reads a wrong cudaDeviceProp layout (see ../README.md, Engines)
if ldd "$EXE" | grep -q 'libcudart.so.12'; then
  echo "$EXE links libcudart.so.12; rebuild it with -DCUDAToolkit_ROOT=/usr/local/cuda-13.3" >&2; exit 2
fi
[ -f "$PACK" ] || { echo "missing $PACK; download it as in ../README.md (Basalt, Setup)" >&2; exit 2; }
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "a DeepSeek server is already running (PID $(cat "$PIDFILE")); ../native/stop.sh first" >&2; exit 2
fi
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is in use; stop the other server first" >&2; exit 2; fi

LOG="$ROOT/logs/$PROFILE-server.log"
CONFIG="$ROOT/logs/$PROFILE-config.json"
PROFILE="$PROFILE" PACK="$PACK" CTX="$CTX" KV="$KV" SPEC="$SPEC" POOL_WORKERS="$POOL_WORKERS" VISION="$VISION" \
HOST="$HOST" PORT="$PORT" python3 -I - > "$CONFIG" <<'EOF'
import json, os
e = os.environ
entry = {
    "model": e["PACK"],
    "alias": e["PROFILE"],
    "max-context": int(e["CTX"]),
    "kv": e["KV"],
    "vision": e["VISION"],
    # agents send max_tokens 65536 whatever the prompt: shorten it to the room left instead of a 400
    "fit-max-tokens": True,
}
if e["SPEC"]:
    entry["spec"] = int(e["SPEC"])
if e["POOL_WORKERS"]:
    entry["pool-workers"] = int(e["POOL_WORKERS"])
print(json.dumps({
    "version": 2,
    "models": [entry],
    "server": {
        "host": e["HOST"],
        "port": int(e["PORT"]),
        "allowed-host": ["*"],
        # the toolkit's chat UI (scripts/start-ui.sh) calls /v1 from this origin in the browser
        "cors-origin": ["http://127.0.0.1:5173", "http://localhost:5173"],
    },
}, indent=2))
EOF

echo "$PROFILE: $PACK"
echo "  context $CTX, KV $KV, vision $VISION, spec ${SPEC:-default}, pool workers ${POOL_WORKERS:-auto}, CPUs ${CPUSET:-all}, bind $HOST:$PORT"
# Own systemd scope (systemd-oomd and memory accounting treat it separately) and own process group (stop.sh
# reaches the server and its engine); coredump_filter 0: a crashed engine holds ~200 GB of pinned host memory.
SCOPE=()
if systemd-run --user --scope --quiet --collect true 2>/dev/null; then
  SCOPE=(systemd-run --user --scope --quiet --collect --unit="$PROFILE-$$")
fi
PIN=()
[ -n "$CPUSET" ] && PIN=(taskset -c "$CPUSET")
cd "$BASALT_DIR"
echo 0 > /proc/self/coredump_filter
# shellcheck disable=SC2086
setsid nohup "${SCOPE[@]}" "${PIN[@]}" "$EXE" serve --config "$CONFIG" --python "$PYTHON" ${EXTRA_ARGS:-} \
    > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "$PROFILE" > "$STATE"
echo "started PID $(cat "$PIDFILE"), log: $LOG; the first start reads the $(( $(stat -c %s "$PACK") / 1000000000 )) GB pack from the SSD"

for _ in $(seq 1 720); do
  curl -sf -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"loaded": *true' && break
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "server exited:"; tail -30 "$LOG"; rm -f "$PIDFILE" "$STATE"; exit 1
  fi
  sleep 5
done
curl -s -m 3 "http://127.0.0.1:$PORT/health" || true; echo
echo "endpoint: http://$HOST:$PORT/v1 (model $PROFILE)"
