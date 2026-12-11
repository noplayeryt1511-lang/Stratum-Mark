#!/usr/bin/env bash
# Benchmark on a phone over adb: generation marked + unmarked, interleaved per prompt (see
# README: thermal throttling on the S25 Ultra would otherwise bias the overhead), plus telemetry.
#
#   bench/android/run_device_bench.sh -s <adb-serial> -d s25ultra [-m "qwen2.5-0.5b llama3.2-1b"]
#        [-q "Q4_0 Q4_K_M Q8_0"] [-n 16] [-l 512] [-t threads]
# Then on the desktop:
#   python3 bench/run_desktop.py --device s25ultra --ppl-only && python3 bench/analyze.py --device s25ultra
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SERIAL=""; DEVICE=""; MODELS="qwen2.5-0.5b llama3.2-1b qwen2.5-1.5b"; QUANTS="Q4_0 Q4_K_M Q8_0"
NPROMPTS=16; MAXLEN=512; THREADS=""; MD="${SM_MODELS_DIR:-/home/user/models}"; COOL_C=36
while getopts "s:d:m:q:n:l:t:M:" o; do case $o in
  s) SERIAL=$OPTARG;; d) DEVICE=$OPTARG;; m) MODELS=$OPTARG;; q) QUANTS=$OPTARG;; n) NPROMPTS=$OPTARG;;
  l) MAXLEN=$OPTARG;; t) THREADS=$OPTARG;; M) MD=$OPTARG;; *) exit 2;; esac; done
[ -n "$DEVICE" ] || { echo "-d <device name> required (e.g. s25ultra, cmf1)"; exit 2; }
ADB="adb ${SERIAL:+-s $SERIAL}"
DIST="$ROOT/dist/android-arm64"; [ -x "$DIST/sm-generate" ] || { echo "run bench/android/build_android.sh first"; exit 1; }
R=/data/local/tmp/stratum-mark
OUTROOT="$ROOT/bench/results/raw/$DEVICE"; mkdir -p "$OUTROOT"

$ADB shell mkdir -p $R/models
$ADB push "$DIST"/. $R/ >/dev/null
$ADB push "$ROOT/bench/android/telemetry.sh" $R/ >/dev/null
$ADB push "$ROOT/bench/keys/bench_key.json" $R/key.json >/dev/null
python3 - "$ROOT" "$NPROMPTS" > "$OUTROOT/prompts_used.jsonl" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1] + "/bench")
from run_desktop import LONG_SUFFIX
rows = [json.loads(l) for l in open(sys.argv[1] + "/bench/prompts/prompts_en.jsonl") if l.strip()][: int(sys.argv[2])]
for r in rows:
    print(json.dumps({"id": r["id"], "prompt": r["prompt"] + LONG_SUFFIX}))
PY
$ADB push "$OUTROOT/prompts_used.jsonl" $R/prompts.jsonl >/dev/null
$ADB shell "chmod 755 $R/sm-generate $R/telemetry.sh"

# device info (same fields the AAR reports)
{
  echo "model=$($ADB shell getprop ro.product.model | tr -d '\r')"
  echo "soc=$($ADB shell getprop ro.soc.model | tr -d '\r')"
  echo "android=$($ADB shell getprop ro.build.version.release | tr -d '\r')"
  echo "features=$($ADB shell grep -m1 Features /proc/cpuinfo | tr -d '\r')"
  echo "memtotal=$($ADB shell grep MemTotal /proc/meminfo | tr -d '\r')"
} > "$OUTROOT/device.txt"
cat "$OUTROOT/device.txt"

cooldown() {  # wait (max 5 min) for battery < COOL_C and Thermal Status 0
  for i in $(seq 1 30); do
    BT=$($ADB shell dumpsys battery | sed -n 's/.*temperature: //p' | tr -d '\r')
    ST=$($ADB shell dumpsys thermalservice | sed -n 's/.*Thermal Status: \([0-9]*\).*/\1/p' | head -1 | tr -d '\r')
    if [ "${BT:-0}" -lt $((COOL_C * 10)) ] && [ "${ST:-0}" = "0" ]; then return; fi
    echo "  cooling down (battery ${BT}/10 C, thermal status ${ST})"; sleep 10
  done
}

files_for() { python3 -c "import json;c=json.load(open('$ROOT/bench/models.json'));m=[m for m in c['models'] if m['name']=='$1'][0];print(m['files'].get('$2',''))"; }

for M in $MODELS; do for Q in $QUANTS; do
  F=$(files_for "$M" "$Q"); [ -n "$F" ] || continue
  [ -f "$MD/$F" ] || { echo "[skip] $MD/$F missing (python3 bench/download_models.py --models $M)"; continue; }
  D="$OUTROOT/$M/$Q"; mkdir -p "$D"
  if [ -s "$D/wm.jsonl" ] && [ "$(wc -l < "$D/wm.jsonl")" -ge "$NPROMPTS" ]; then continue; fi
  if ! $ADB shell "[ -f $R/models/$F ]"; then echo "[push] $F"; $ADB push "$MD/$F" $R/models/ >/dev/null; fi
  cooldown
  echo "[run] $DEVICE $M $Q"
  $ADB shell "cd $R && rm -f wm.jsonl plain.jsonl tele.csv && \
    (LD_LIBRARY_PATH=$R ./sm-generate -m models/$F --key-file key.json --prompts prompts.jsonl \
      --interleave wm.jsonl plain.jsonl -n $MAXLEN --temp 0.7 --top-k 40 --top-p 0.95 --seed 1234 -c 2048 \
      ${THREADS:+-t $THREADS} > gen.log 2>&1 & PID=\$!; sh ./telemetry.sh \$PID tele.csv; wait \$PID)"
  $ADB pull $R/wm.jsonl "$D/wm.jsonl" >/dev/null
  $ADB pull $R/plain.jsonl "$D/plain.jsonl" >/dev/null
  $ADB pull $R/tele.csv "$D/telemetry.csv" >/dev/null
  SIZE=$(stat -c %s "$MD/$F")
  echo "{\"model\":\"$M\",\"quant\":\"$Q\",\"file\":\"$F\",\"size_bytes\":$SIZE,\"device\":\"$DEVICE\",\"interleaved\":true}" > "$D/model.json"
done; done
echo "done: $OUTROOT"
