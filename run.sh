#!/bin/sh
# Records one full run in results/<name>/<UTC time>/: the environment, then every test (text, and CSV with quartiles
# and the clock each figure was measured at). Earlier runs stay beside it.
# Usage: ./run.sh <name>   e.g. ./run.sh m1-pro-16c. Plug in (or set ALLOW_BATTERY=1), close other GPU work, leave
# the machine idle: the script waits for a quiet GPU before each test.
set -eu
name=${1:?usage: ./run.sh <name>}
power=$(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")
if [ "$power" != "AC Power" ] && [ "${ALLOW_BATTERY:-0}" != 1 ]; then
  echo "on $power: the GPU's clock drops and wanders on battery; plug in, or set ALLOW_BATTERY=1" >&2
  exit 1
fi
dir=results/$name/$(date -u +%Y-%m-%dT%H%MZ)
mkdir -p "$dir"
make -s probe
{
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (modified)')"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "sdk: $(xcrun --sdk macosx --show-sdk-version 2>/dev/null || echo unknown)"
  echo "compiler: $(c++ --version | head -1)"
  echo "power: $power"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
  echo "gpu cores: $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/ {print $2; exit}')"
  ./probe env
} > "$dir/env.txt"
# Waits until other GPU work is low for 10 seconds: a busy screen alone can halve some figures.
quiet() {
  while :; do
    over=0 unknown=0
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
      u=$(ioreg -r -d 1 -c IOAccelerator | sed -n 's/.*"Device Utilization %"=\([0-9]*\).*/\1/p' | head -1)
      if [ -z "$u" ]; then unknown=1; break; fi
      [ "$u" -gt 10 ] && over=$((over + 1))
      sleep 0.5
    done
    if [ "$unknown" = 1 ]; then echo "   cannot read the GPU's utilization; going on without waiting" | tee -a "$dir/env.txt"; return; fi
    [ "$over" -le 2 ] && return
    echo "   the GPU is busy, waiting"
  done
}
for mode in instructions memory tile passes experts; do
  quiet
  echo "== $mode"
  ./probe "$mode" --csv "$dir/results.csv" > "$dir/$mode.txt"
done
echo "done: $dir"
