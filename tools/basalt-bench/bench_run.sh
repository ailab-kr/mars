#!/bin/bash
# bench_run.sh — queued, unattended feasibility bench: Basalt v0.7.3 vs llama.cpp b12973, Qwen4-35B-A3B, GPU 0 only.
# Gates (in order): model pack downloaded + verified (size, sha256) -> EAG training chain done (R1_DONE)
#   -> both GPUs < 1500 MiB and >= 20 GiB RAM available (give up after 3 h). ~/basalt/HOLD stops it at any gate/phase.
# Then (hard limit 2.5 h): basalt-probe (report only) -> basalt serve :18080 + bench -> stop
#   -> llama-server :18081 (AI MAX Qwen4 flags) + bench -> stop -> report.md -> ~/basalt/BENCH_DONE.
# Watchdog: kills the bench servers if any GPU > 15872 MiB used or MemAvailable < 4 GiB. Servers are always cleaned up.
# Never touches AI MAX services, the training chain, or GPU 1 (CUDA_VISIBLE_DEVICES=0 for everything it starts).
set -u
export PATH=/usr/lib/wsl/lib:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

BD=$HOME/basalt
BB=$BD/v0.7.3/basalt-v0.7.3-linux-x64
PACK=$BD/models/qwen4/Qwen4-35B-A3B-NVFP4.basalt
PACK_REPO=jesdga/Qwen4-35B-A3B-Basalt
PACK_NAME=Qwen4-35B-A3B-NVFP4.basalt
PACK_SHA_FALLBACK=09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0   # LFS etag seen in the hf download blob name
CFG=$BD/basalt_config.json
VPY=$BD/venv/bin/python
BENCH=$BD/bench/bench.py
DLD=$BD/models/DL_DONE
R1=$HOME/eag_runs/q4lora/r1/R1_DONE
HOLD=$BD/HOLD
DONE=$BD/BENCH_DONE
GGUF=$HOME/models/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
LDIR=$HOME/llama-b12973/bin/llama-b12973
LCUDART=$HOME/llama-b12973/bin/cudart-llama-b12973-bin-ubuntu-cuda-13.5-x64
BPORT=18080; LPORT=18081
VRAM_CAP=15872; RAM_MIN=4096; GPU_IDLE=1500; RAM_START_MIN=20480
GPU_WAIT_MAX=10800; HARD=9000; R1_WAIT_MAX=129600; DL_WAIT_MAX=86400

OUT=$BD/bench/out/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
LOG=$OUT/run.log; NOTES=$OUT/notes.txt; MON=$OUT/mon.csv
echo "$$" > "$BD/bench/bench_run.pid"
log(){ echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
note(){ echo "$*" >> "$NOTES"; log "NOTE $*"; }
phase(){ echo "$1" > "$OUT/phase"; log "== phase $1"; }
WD_PID=""; STATUS="incomplete"

kill_group(){  # kill_group NAME: TERM then KILL the process group whose leader pid is in $OUT/NAME.pid
  local f=$OUT/$1.pid p
  [ -f "$f" ] || return 0
  p=$(cat "$f")
  if kill -0 "$p" 2>/dev/null; then
    kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null
  fi
  rm -f "$f"
}
kill_servers(){
  kill_group probe; kill_group basalt; kill_group llama
  # belt and braces: only our own ports / config / pack
  pkill -f "llama-server.*--port $LPORT" 2>/dev/null
  pkill -f "basalt-probe --model $PACK" 2>/dev/null
  pkill -f "$CFG" 2>/dev/null
  return 0
}
make_report(){
  local res=()
  for n in basalt llama; do [ -f "$OUT/$n.json" ] && res+=("$OUT/$n.json"); done
  if [ ${#res[@]} -gt 0 ]; then
    python3 -I "$BENCH" report --results "${res[@]}" --mon "$MON" --notes "$NOTES" --out "$OUT/report.md" > /dev/null 2>>"$LOG" \
      && cp "$OUT/report.md" "$BD/bench/report.md"
  else
    { echo "# Basalt bench: no results"; echo; echo "status: $STATUS"; echo; echo '```'; cat "$NOTES" 2>/dev/null; echo '```'; } > "$BD/bench/report.md"
  fi
}
cleanup(){
  local rc=$?
  trap - EXIT INT TERM HUP
  kill_servers
  [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null
  make_report
  echo "status=$STATUS out=$OUT report=$BD/bench/report.md finished=$(date '+%F %T') rc=$rc" > "$DONE"
  log "DONE status=$STATUS"
  rm -f "$BD/bench/bench_run.pid"
}
trap cleanup EXIT
trap 'STATUS="killed-signal"; exit 1' INT TERM HUP
finish(){ STATUS="$1"; note "finish: $1"; exit 0; }
held(){ [ -e "$HOLD" ] && finish "HOLD file present ($HOLD)"; return 0; }
gpu_used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | paste -sd, -; }
mem_avail(){ awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

rm -f "$DONE"
log "launcher start pid=$$ out=$OUT"
note "host=$(hostname) start=$(date '+%F %T')"

# ---------------------------------------------------------------- gate 1: pack downloaded and verified
phase wait_dl
t0=$(date +%s)
until [ -f "$DLD" ]; do
  held
  [ $(( $(date +%s) - t0 )) -gt $DL_WAIT_MAX ] && finish "DL_TIMEOUT (no $DLD after ${DL_WAIT_MAX}s)"
  sleep 60
done
grep -q DL_OK "$DLD" || finish "DL_FAIL ($(head -c 200 "$DLD"))"
[ -f "$PACK" ] || finish "PACK_MISSING ($PACK)"
META=$(python3 -I - "$PACK_REPO" "$PACK_NAME" <<'EOF' 2>/dev/null
import json, sys, urllib.request
repo, name = sys.argv[1], sys.argv[2]
try:
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=60) as r:
        for e in json.load(r):
            if e.get("path") == name:
                l = e.get("lfs") or {}
                print(l.get("oid", ""), l.get("size", e.get("size", "")))
                break
except Exception:
    pass
EOF
)
EXP_SHA=$(echo "$META" | awk '{print $1}'); EXP_SIZE=$(echo "$META" | awk '{print $2}')
[ -z "$EXP_SHA" ] && { EXP_SHA=$PACK_SHA_FALLBACK; note "HF API metadata unavailable: using sha from the download blob name"; }
SIZE=$(stat -c %s "$PACK")
note "pack size=$SIZE expected_size=${EXP_SIZE:-unknown(~34.4e9)}"
if [ -n "$EXP_SIZE" ]; then
  [ "$SIZE" = "$EXP_SIZE" ] || finish "PACK_SIZE_MISMATCH ($SIZE != $EXP_SIZE)"
else
  [ "$SIZE" -gt 34000000000 ] && [ "$SIZE" -lt 35000000000 ] || finish "PACK_SIZE_ODD ($SIZE)"
fi
log "sha256 of pack (idle io, low prio)..."
SHA=$(nice -n 19 ionice -c3 sha256sum "$PACK" | awk '{print $1}')
note "pack sha256=$SHA expected=$EXP_SHA"
[ "$SHA" = "$EXP_SHA" ] || finish "PACK_SHA_MISMATCH"

# ---------------------------------------------------------------- gate 2: training chain done
phase wait_r1
t0=$(date +%s)
until [ -f "$R1" ]; do
  held
  [ $(( $(date +%s) - t0 )) -gt $R1_WAIT_MAX ] && finish "R1_TIMEOUT (no $R1 after ${R1_WAIT_MAX}s)"
  sleep 60
done
note "R1_DONE seen $(date '+%F %T')"

# ---------------------------------------------------------------- gate 3: GPUs idle, RAM free, ports free
phase wait_gpu
t0=$(date +%s); ok=0
while :; do
  held
  U=$(gpu_used); A=$(mem_avail)
  IFS=, read -r g0 g1 <<<"$U"
  if [ -n "${g0:-}" ] && [ -n "${g1:-}" ] && [ "$g0" -lt $GPU_IDLE ] && [ "$g1" -lt $GPU_IDLE ] && [ "$A" -ge $RAM_START_MIN ] \
     && ! ss -ltn 2>/dev/null | grep -qE ":($BPORT|$LPORT)\b"; then
    ok=$((ok + 1)); [ $ok -ge 3 ] && break
  else
    ok=0
  fi
  [ $(( $(date +%s) - t0 )) -gt $GPU_WAIT_MAX ] && finish "GPU_BUSY (gpus=$U memavail=${A}MiB after ${GPU_WAIT_MAX}s)"
  sleep 30
done
note "gates passed $(date '+%F %T'): gpus=$(gpu_used) memavail=$(mem_avail)MiB"

# ---------------------------------------------------------------- watchdog
DEADLINE=$(( $(date +%s) + HARD ))
echo "ts,phase,gpu0,gpu1,memavail_mib" > "$MON"
(
  trap - EXIT
  while :; do
    U=$(gpu_used); A=$(mem_avail); IFS=, read -r g0 g1 <<<"$U"
    echo "$(date +%s),$(cat "$OUT/phase" 2>/dev/null),${g0:-0},${g1:-0},$A" >> "$MON"
    why=""
    { [ -n "${g0:-}" ] && [ "$g0" -gt $VRAM_CAP ]; } && why="GPU0 ${g0}MiB > $VRAM_CAP"
    { [ -n "${g1:-}" ] && [ "$g1" -gt $VRAM_CAP ]; } && why="GPU1 ${g1}MiB > $VRAM_CAP"
    [ "$A" -lt $RAM_MIN ] && why="MemAvailable ${A}MiB < $RAM_MIN"
    [ "$(date +%s)" -gt $DEADLINE ] && { why="hard timeout ${HARD}s"; touch "$OUT/DEADLINE"; }
    [ -e "$HOLD" ] && { why="HOLD file"; touch "$OUT/DEADLINE"; }
    if [ -n "$why" ]; then
      echo "$(date '+%F %T') phase=$(cat "$OUT/phase" 2>/dev/null) $why" >> "$OUT/WATCHDOG_KILL"
      echo "$(date '+%F %T') WATCHDOG kill: $why" >> "$LOG"
      kill_servers
      pkill -f "bench.py run .*--out $OUT/" 2>/dev/null
    fi
    sleep 2
  done
) &
WD_PID=$!

left(){ echo $(( DEADLINE - $(date +%s) )); }
stop_if_deadline(){ [ -e "$OUT/DEADLINE" ] && finish "stopped: $(tail -1 "$OUT/WATCHDOG_KILL" 2>/dev/null)"; return 0; }
start_group(){  # start_group NAME LOGFILE CMD... : new session (own process group), pid -> $OUT/NAME.pid
  local name=$1 lf=$2; shift 2
  setsid "$@" > "$lf" 2>&1 < /dev/null &
  echo $! > "$OUT/$name.pid"
  log "started $name pid=$(cat "$OUT/$name.pid"): $*"
}
alive(){ [ -f "$OUT/$1.pid" ] && kill -0 "$(cat "$OUT/$1.pid")" 2>/dev/null; }
wait_gpu0_free(){  # after a server stops, GPU0 must drop back (up to 3 min)
  for _ in $(seq 1 36); do IFS=, read -r g0 _g1 <<<"$(gpu_used)"; [ "${g0:-99999}" -lt $GPU_IDLE ] && return 0; sleep 5; done
  note "GPU0 still at ${g0}MiB 3 min after stopping a server"; return 1
}

# ---------------------------------------------------------------- phase A: basalt-probe (report only, changes nothing)
phase probe
held; stop_if_deadline
start_group probe "$OUT/probe.log" env CUDA_VISIBLE_DEVICES=0 "$BB/bin/basalt-probe" --model "$PACK" --gpu 0 \
  -- --kv int8 --max-context 32768 --vram-reserve-mib 1024 --ram-reserve-mib 6144
t0=$(date +%s)
while alive probe; do
  [ $(( $(date +%s) - t0 )) -gt 1500 ] && { note "probe: timeout 25 min, killed"; kill_group probe; break; }
  [ -e "$OUT/DEADLINE" ] && break
  sleep 5
done
note "probe: exit; suggestions: $(grep -iE 'suggest|--pool-workers|--adapt|--prefill-cpu-share|error' "$OUT/probe.log" | head -8 | tr '\n' ' ' | cut -c1-600)"
kill_group probe; wait_gpu0_free; stop_if_deadline

# ---------------------------------------------------------------- phase B: basalt serve + bench
phase basalt_load
held
start_group basalt "$OUT/basalt_server.log" env CUDA_VISIBLE_DEVICES=0 "$BB/bin/basalt" serve --config "$CFG" --python "$VPY"
t0=$(date +%s); loaded=0
while alive basalt; do
  H=$(curl -s -m 5 "http://127.0.0.1:$BPORT/health" 2>/dev/null)
  if echo "$H" | python3 -I -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get("loaded") is True else 1)' 2>/dev/null; then loaded=1; break; fi
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { note "basalt: not loaded after 15 min (last health: ${H:0:200})"; break; }
  [ -e "$OUT/DEADLINE" ] && break
  sleep 5
done
note "basalt: load_s=$(( $(date +%s) - t0 )) loaded=$loaded gpus=$(gpu_used) memavail=$(mem_avail)MiB"
grep -E '\[server\] (auto|kv|slots|ready|loaded|VRAM|RAM)' "$OUT/basalt_server.log" | head -20 >> "$NOTES"
if [ $loaded = 1 ]; then
  phase basalt_bench
  L=$(left); [ "$L" -gt 600 ] || L=600
  timeout "$L" python3 -I "$BENCH" run --url "http://127.0.0.1:$BPORT" --name basalt --model qwen4-basalt --flavor basalt \
    --pid "$(cat "$OUT/basalt.pid")" --out "$OUT/basalt.json" --note "Basalt v0.7.3 NVFP4 pack, kv int8, ctx 32768, max-running 4, GPU0" \
    >> "$OUT/bench_basalt.log" 2>&1
  note "basalt bench exit=$?"
else
  note "basalt: server log tail: $(tail -5 "$OUT/basalt_server.log" | tr '\n' ' ' | cut -c1-800)"
fi
EL=$(grep -o 'engine log: [^ ]*' "$OUT/basalt_server.log" | head -1 | cut -d' ' -f3)
[ -n "$EL" ] && [ -f "$EL" ] && tail -c 2000000 "$EL" > "$OUT/basalt_engine.log"
phase basalt_stop
kill_group basalt; wait_gpu0_free; stop_if_deadline

# ---------------------------------------------------------------- phase C: llama.cpp baseline (AI MAX Qwen4 flags) + bench
if [ -f "$GGUF" ] && [ -x "$LDIR/llama-server" ]; then
  phase llama_load
  held
  rm -f "$OUT/WATCHDOG_KILL.prev"; [ -f "$OUT/WATCHDOG_KILL" ] && mv "$OUT/WATCHDOG_KILL" "$OUT/WATCHDOG_KILL.basalt"
  # AI MAX / PC2 Qwen4 setup: b12973, -ngl 99 --n-cpu-moe 24, -fa on, q8_0 KV, --jinja, cores 10-23 with -t 12.
  # Bench changes: ctx 32768 shared by 4 slots (-np 4 -kvu) to match Basalt's 32K + 4 slots; thinking off server-side.
  start_group llama "$OUT/llama_server.log" env CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$LDIR:$LCUDART" \
    taskset -c 10-23 "$LDIR/llama-server" -m "$GGUF" -ngl 99 --n-cpu-moe 24 -c 32768 -np 4 -kvu -fa on \
    -ctk q8_0 -ctv q8_0 --jinja -t 12 --reasoning off --alias qwen4-llama --host 127.0.0.1 --port $LPORT
  t0=$(date +%s); loaded=0
  while alive llama; do
    curl -sf -m 5 "http://127.0.0.1:$LPORT/health" 2>/dev/null | grep -q '"ok"' && { loaded=1; break; }
    [ $(( $(date +%s) - t0 )) -gt 900 ] && { note "llama: not ready after 15 min"; break; }
    [ -e "$OUT/DEADLINE" ] && break
    sleep 5
  done
  note "llama: load_s=$(( $(date +%s) - t0 )) loaded=$loaded gpus=$(gpu_used) memavail=$(mem_avail)MiB"
  if [ $loaded = 1 ]; then
    phase llama_bench
    L=$(left); [ "$L" -gt 600 ] || L=600
    timeout "$L" python3 -I "$BENCH" run --url "http://127.0.0.1:$LPORT" --name llama.cpp --model qwen4-llama --flavor llama \
      --pid "$(cat "$OUT/llama.pid")" --out "$OUT/llama.json" \
      --note "llama.cpp b12973 UD-Q4_K_M, n-cpu-moe 24, q8_0 KV, ctx 32768 -np 4 -kvu, GPU0, taskset 10-23 -t 12" \
      >> "$OUT/bench_llama.log" 2>&1
    note "llama bench exit=$?"
  else
    note "llama: server log tail: $(tail -5 "$OUT/llama_server.log" | tr '\n' ' ' | cut -c1-800)"
  fi
  phase llama_stop
  kill_group llama; wait_gpu0_free
else
  note "llama.cpp baseline skipped: GGUF or llama-server missing ($GGUF, $LDIR/llama-server) — Basalt-only run"
fi

phase report
STATUS="complete"
exit 0
