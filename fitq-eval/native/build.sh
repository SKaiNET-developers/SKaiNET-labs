#!/usr/bin/env bash
# Builds the fq3 and fq4 kernels, and with a SKaiNET checkout also the comparison with its Q4_K kernel.
#   ./build.sh [path/to/SKaiNET]      CC=... and OUT=... override the compiler and the output folder
set -euo pipefail
cd "$(dirname "$0")"
CC=${CC:-cc}; OUT=${OUT:-build}; SKAINET=${1:-}
mkdir -p "$OUT"
FLAGS="-std=c11 -O3 -Wall -Wextra -ffp-contract=off -fno-math-errno -fno-trapping-math"
arch=$("$CC" -dumpmachine)
variant() {
  local bits
  for bits in 3 4; do
    "$CC" $FLAGS "${@:2}" -DFITQ_BITS=$bits -DFITQ_VARIANT="$1" -c fitq_kernels_impl.c -o "$OUT/fq${bits}_$1.o"
    objects+=("$OUT/fq${bits}_$1.o")
  done
}
objects=()
variant scalar
case "$arch" in
  x86_64*) variant avx2 -mavx2; variant avx512vnni -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mprefer-vector-width=512 ;;
  aarch64*|arm64*) variant neon -march=armv8.2-a+dotprod ;;
  *) echo "only the scalar kernels are available for $arch" ;;
esac
"$CC" $FLAGS -c fitq_kernels.c -o "$OUT/fitq_kernels.o"
objects+=("$OUT/fitq_kernels.o")
"$CC" $FLAGS check.c "${objects[@]}" -lm -o "$OUT/check"
[ -n "$SKAINET" ] || exit 0

native="$SKAINET/skainet-backends/skainet-backend-native-cpu/native"
[ -f "$native/src/q4k_matmul.c" ] || { echo "no SKaiNET checkout at $SKAINET"; exit 1; }
# The same optimization flags as SKaiNET's CMakeLists.txt.
shipped="-std=c11 -O3 -ffast-math -funroll-loops -fPIC -I$native/include -I$native/src"
bench() { # name, extra flags for SKaiNET's kernel, source of skainet_run_rows
  "$CC" $shipped $2 -c "$native/src/q4k_matmul.c" -o "$OUT/q4k_$1.o"
  "$CC" $shipped -c "$native/src/skainet_cpu_features.c" -o "$OUT/cpu_$1.o"
  "$CC" -std=c11 -O3 -I"$native/include" -I"$native/src" -c "$3" -o "$OUT/threads_$1.o"
  "$CC" -std=c11 -O2 -I. -I"$native/include" -I"$native/src" bench.c "${objects[@]}" \
    "$OUT/q4k_$1.o" "$OUT/cpu_$1.o" "$OUT/threads_$1.o" -lm -lpthread -o "$OUT/bench_$1"
}
printf '#include "skainet_row_threads.h"\nvoid skainet_run_rows(skainet_row_range_fn fn, void *ctx, int32_t n) { fn(ctx, 0, n); }\n' > "$OUT/one_thread.c"
case "$arch" in
  aarch64-*linux*) base="-march=armv8.2-a+fp16+dotprod" ;;
  *) base="" ;;
esac
bench shipped_1t "$base" "$OUT/one_thread.c"
bench shipped_4t "$base" "$native/src/skainet_row_threads.c"
case "$arch" in x86_64*)
  bench avx2_1t "-mavx2 -mfma" "$OUT/one_thread.c"
  bench avx2_4t "-mavx2 -mfma" "$native/src/skainet_row_threads.c" ;;
esac
