#!/usr/bin/env bash
# Unified engine 6 GB-class test: release RDNA3 moe-cache + Facet table.
set -euo pipefail
W=/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work
BIN="$W/loom-scion-absorb/build-hip-unified/bin"
MODEL="$W/models-qwen4/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf"
TABLE="$W/models-qwen4/Facet-Qwen4-35B-A4B-table-PLE.gguf"
PORT=1254
CACHE="${CACHE:-2048}"
export HIP_VISIBLE_DEVICES="${GPU:-1}"
export MOE_EXPERT_CACHE_MIB="$CACHE"
export MOE_EXPERT_CACHE_RESERVE_MIB="${RESERVE:-512}"

vram() {
  for f in /sys/class/drm/card0/device/mem_info_vram_used /sys/class/drm/card1/device/mem_info_vram_used; do
    printf '%s=%s ' "$(basename "$(dirname "$(dirname "$f")")")" "$(cat "$f")"
  done
  echo
}

echo "== unified 6 GB test: cache=$CACHE MiB, GPU=$HIP_VISIBLE_DEVICES"
if [ -n "${NCMOE:-}" ]; then
  MOE_ARGS=(-ncmoe "$NCMOE")
else
  MOE_ARGS=(-cmoe)
fi
"$BIN/llama-server" -m "$MODEL" --ple "$TABLE" -c 2048 -np 1 -ngl 99 "${MOE_ARGS[@]}" \
  --moe-cache-mib "$CACHE" --jinja \
  --host 127.0.0.1 --port "$PORT" > "$W/loom-scion-absorb/unified-facet-6gb-server.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; wait $SRV 2>/dev/null || true' EXIT
for i in $(seq 1 600); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SRV" 2>/dev/null || { echo SERVER_DIED; tail -30 "$W/loom-scion-absorb/unified-facet-6gb-server.log"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo SERVER_TIMEOUT; tail -30 "$W/loom-scion-absorb/unified-facet-6gb-server.log"; exit 1; }
echo "== loaded in ${i}s"; echo -n "vram idle: "; vram

python3 - "$PORT" <<'PY'
import json, sys, urllib.request, time
port = sys.argv[1]
body = {"messages": [{"role": "user", "content": "What is 2+2? Reply with only the number."}],
        "max_tokens": 32, "temperature": 0, "cache_prompt": False}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.loads(r.read())
print("answer:", d["choices"][0]["message"].get("content", "").strip()[:120])
print("finish:", d["choices"][0].get("finish_reason"), "wall_s:", round(time.time() - t0, 2))
print("usage:", d.get("usage"))
PY
echo -n "vram after: "; vram
kill "$SRV" 2>/dev/null || true
wait "$SRV" 2>/dev/null || true
trap - EXIT
