#!/usr/bin/env bash
# Times SKaiNET's Q4_K kernel from two checkouts against each other, one thread, three runs, about 1 minute.
#   ./run.sh <old checkout> <new checkout> <label>      writes results/<label>.txt
# CC=... overrides the compiler, CORE=... the core (Linux only). Works with the bash 3.2 of macOS.
set -uo pipefail
[ $# = 3 ] || { sed -n '2,4p' "$0"; exit 2; }
OLD=$(cd "$1" && pwd) || exit 2; NEW=$(cd "$2" && pwd) || exit 2; L=$3; CC=${CC:-cc}; export LC_ALL=C
cd "$(dirname "$0")"; mkdir -p build results; O=results/$L.txt
[ ! -e "$O" ] || { echo "$O exists already: use another label, results are never overwritten"; exit 2; }
die() { echo "RESULT $L: INVALID, $*" | tee -a "$O"; exit 1; }
{ echo "label $L, $(date '+%Y-%m-%d %H:%M')"; uname -srm
  echo "old $(git -C "$OLD" rev-parse HEAD)"; echo "new $(git -C "$NEW" rev-parse HEAD)"
  if [ "$(uname -s)" = Darwin ]; then sysctl -n machdep.cpu.brand_string; pmset -g | grep -i lowpowermode; pmset -g batt | head -1
  else lscpu | grep -E 'Model name|^CPU\(s\)|max MHz'; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; fi
  uptime | sed 's/.*load/load/'; $CC --version | head -1; } > "$O" 2>&1
case "$(uname -m)" in arm64|aarch64) ;; *) die "this machine is not ARM";; esac
PIN=""; ARCH=""
if [ "$(uname -s)" = Linux ]; then
  grep -qw asimddp /proc/cpuinfo || die "the CPU has no asimddp (dotprod)"
  ARCH="-march=armv8.2-a+fp16+dotprod"
  # A core of the fastest kind.
  C=${CORE:-$(for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq; do [ -r "$f" ] && echo "$(cat "$f") $(echo "$f" | sed 's/.*cpu\/cpu\([0-9]*\).*/\1/')"; done | sort -n -k1,1 -k2,2 | tail -1 | cut -d' ' -f2)}
  [ -n "$C" ] || die "no fastest core found, set it: CORE=<number> ./run.sh ... (see lscpu -e)"
  PIN="taskset -c $C"; echo "pinned to core $C" >> "$O"
fi
# The same optimization flags as SKaiNET's CMakeLists.txt.
F="-std=c11 -D_GNU_SOURCE -O3 -ffast-math -funroll-loops $ARCH"
[ "$(uname -s)" = Darwin ] && F="-std=c11 -O3 -ffast-math -funroll-loops"
N=skainet-backends/skainet-backend-native-cpu/native
build() {
  local v d
  for v in old new; do
    [ $v = old ] && d=$OLD/$N || d=$NEW/$N
    $CC $F -I"$d/include" -I"$d/src" -Dskainet_q4k_matmul=${v}_feed -Dskainet_q4k_matmul_rm=${v}_rm -c "$d/src/q4k_matmul.c" -o build/$v.o || return 1
  done
  $CC $F -I"$d/include" -I"$d/src" -c "$d/src/skainet_cpu_features.c" -o build/cpu.o &&
  $CC $F -I"$d/include" -I"$d/src" time.c build/old.o build/new.o build/cpu.o -lm ${LD:-} -o build/time
}
build >> "$O" 2>&1 || die "build failed, see $O"
for i in 1 2 3; do echo "run $i" >> "$O"; $PIN build/time >> "$O" 2>&1 || die "run $i failed or its bits differ, see $O"; done
[ "$(grep -c 'same bits: yes' "$O")" = 6 ] || die "expected 6 lines with 'same bits: yes'"
M=$(sed -n 's/^4096 x 8192.*factor \([0-9.]*\) .*/\1/p' "$O" | sort -n | sed -n 2p)
V=$(awk -v f="$M" 'BEGIN { print (f >= 1.15) ? "PASS" : "FAIL" }')
echo "RESULT $L: $V, median factor $M on the large matrix (needed: 1.15), same bits: yes" >> "$O"
cat "$O"
