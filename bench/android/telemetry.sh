#!/system/bin/sh
# telemetry.sh <watch_pid> <out_csv>  -- runs on the phone, no root needed.
# Generalised from ARPL findings/quant-thermal-ambiguity/cmf_sampler.sh: HAL temperatures and
# Thermal Status from thermalservice, current clock of every cpufreq policy, battery temperature.
WATCH="$1"; CSV="$2"
T0=$(date +%s%N)
POLS=$(ls -d /sys/devices/system/cpu/cpufreq/policy* 2>/dev/null)
HDR="t_s,cpu_c,skin_c,soc_c,thermal_status,batt_c"
for P in $POLS; do HDR="$HDR,$(basename $P)_khz"; done
echo "$HDR" > "$CSV"
while kill -0 "$WATCH" 2>/dev/null; do
  NOW=$(date +%s%N)
  T=$(awk "BEGIN{printf \"%.2f\", ($NOW-$T0)/1000000000}")
  D=$(dumpsys thermalservice)
  BLK=$(echo "$D" | sed -n '/Current temperatures from HAL/,/Current cooling/p')
  CPU=$(echo "$BLK"  | sed -n 's/.*mValue=\([0-9.]*\).*mName=CPU.*/\1/p'  | head -1)
  SKIN=$(echo "$BLK" | sed -n 's/.*mValue=\([0-9.]*\).*mName=SKIN.*/\1/p' | head -1)
  SOC=$(echo "$BLK"  | sed -n 's/.*mValue=\([0-9.]*\).*mName=SOC.*/\1/p'  | head -1)
  ST=$(echo "$D" | sed -n 's/.*Thermal Status: \([0-9]*\).*/\1/p' | head -1)
  BT=$(dumpsys battery | sed -n 's/.*temperature: //p')
  ROW="$T,$CPU,$SKIN,$SOC,$ST,$BT"
  for P in $POLS; do ROW="$ROW,$(cat $P/scaling_cur_freq 2>/dev/null)"; done
  echo "$ROW" >> "$CSV"
  sleep 2
done
