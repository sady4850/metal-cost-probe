#!/bin/sh
# Records one machine's full run in results/<name>/: the environment, then every test (text and CSV).
# Usage: ./run.sh <name>   e.g. ./run.sh m1-pro-16c. Plug in, close other GPU work, and leave the machine idle: the script waits for a quiet GPU.
set -eu
name=${1:?usage: ./run.sh <name>}
dir=results/$name
mkdir -p "$dir"
make -s probe
{
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (modified)')"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "sdk: $(xcrun --sdk macosx --show-sdk-version 2>/dev/null || echo unknown)"
  echo "compiler: $(c++ --version | head -1)"
  echo "power: $(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
  echo "gpu cores: $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/ {print $2; exit}')"
  ./probe env
} > "$dir/env.txt"
rm -f "$dir/results.csv"
# Waits until other GPU work is low for 10 seconds: a busy screen alone can halve these figures.
quiet() {
  while :; do
    over=0
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
      u=$(ioreg -r -d 1 -c IOAccelerator | sed -n 's/.*"Device Utilization %"=\([0-9]*\).*/\1/p' | head -1)
      [ "${u:-0}" -gt 10 ] && over=$((over + 1))
      sleep 0.5
    done
    [ "$over" -le 2 ] && return
    echo "   the GPU is busy, waiting"
  done
}
for mode in instructions memory passes; do
  quiet
  echo "== $mode"
  ./probe "$mode" --csv "$dir/results.csv" > "$dir/$mode.txt"
done
echo "done: $dir"
