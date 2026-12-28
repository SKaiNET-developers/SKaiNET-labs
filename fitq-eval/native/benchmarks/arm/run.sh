#!/usr/bin/env bash
set -euo pipefail
core=$(cd "${1:?Pass the path to the SKaiNET checkout}" && pwd)
cd "$(dirname "$0")/../.."
export LC_ALL=C
uname -smr
"${CC:-cc}" --version | sed -n '1p'
bash build.sh "$core"
"${PYTHON:-python3}" test.py
for i in 1 2 3 4 5; do
  order="1 4"
  if (( i % 2 == 0 )); then order="4 1"; fi
  for t in $order; do
    echo "Run $i threads $t"
    ./build/bench_shipped_${t}t 5
  done
done
for t in 1 4; do
  echo "Sensitivity: threads $t, 21 rounds"
  ./build/bench_shipped_${t}t 21
done
