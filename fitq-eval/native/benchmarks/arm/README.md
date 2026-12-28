# ARM CPU measurements for fq3, fq4 and SKaiNET Q4_K

On 28 December 2026, NEON `fq3` exceeded 50% of Q4_K throughput on both machines
at one and four threads. The updated `fq4` cleared that threshold in three
of four cases. On the DGX Spark at four threads it reached 49.8% (49.2–50.2%).
The separate 21-round check printed 50% after rounding (12.1 / 24.3 ≈ 49.8%).

| CPU | Threads | Original fq4 rerun | Updated fq4 | New fq3 | fq4 speedup |
|---|---:|---:|---:|---:|---:|
| Apple M1 Pro | 1 | 44.9% | 75.1% | 93.6% | 1.68× |
| Apple M1 Pro | 4 | 37.8% | 57.1% | 75.3% | 1.54× |
| DGX Spark | 1 | 45.4% | 58.0% | 69.6% | 1.28× |
| DGX Spark | 4 | 39.2% | 49.8% | 56.1% | 1.27× |

Percentages use each machine's own Q4_K baseline. Speedup divides the original
rerun's median milliseconds by the updated median on the same machine.
Both builds used SKaiNET `1.0.0-beta01`. The Spark finished every updated
kernel sweep faster in absolute time, including Q4_K.

One sweep covers 196 attention and MLP projections with Qwen3-1.7B shapes and
synthetic weights. The fq4 path includes rotations and activation quantization.
This measures CPU kernel throughput. It does not measure model quality, GPU
performance or generated tokens per second.

## Results

Each cell shows the median and [minimum, maximum] across five invocations.
For each invocation we divide Q4_K time by the corresponding FITQ time and multiply by 100,
using the printed median milliseconds. The median of these paired ratios
can differ from the ratio of the two medians. Higher percentages are better
for FITQ. The last column reports a separate longer run using the benchmark's
own percentage, calculated before times are rounded.

### Updated kernels · Labs 627e5c6

[Mac log](m1-pro-beta.txt) · [Spark log](spark-beta.txt)

| Machine | Threads | FITQ ms | Q4_K ms | Relative throughput (%) | 21 rounds (FITQ ms / Q4_K ms / relative) |
|---|---:|---:|---:|---:|---:|
| m1-pro-beta fq3 | 1 | 67.1 [67.0, 67.6] | 63.1 [62.7, 79.9] | 93.6 [93.4, 119.3] | 67.2 / 62.7 / 93% |
| m1-pro-beta fq4 | 1 | 83.7 [83.3, 85.4] | 63.1 [62.7, 79.9] | 75.1 [74.0, 94.2] | 84.0 / 62.7 / 75% |
| m1-pro-beta fq3 | 4 | 23.6 [23.5, 23.9] | 17.7 [17.6, 18.8] | 75.3 [74.6, 78.7] | 23.3 / 17.5 / 75% |
| m1-pro-beta fq4 | 4 | 31.0 [31.0, 31.5] | 17.7 [17.6, 18.8] | 57.1 [56.8, 59.7] | 30.9 / 17.5 / 57% |
| spark-beta fq3 | 1 | 61.5 [61.1, 61.9] | 42.8 [42.7, 42.9] | 69.6 [69.0, 69.9] | 61.8 / 42.8 / 69% |
| spark-beta fq4 | 1 | 73.8 [73.7, 74.0] | 42.8 [42.7, 42.9] | 58.0 [57.7, 58.1] | 74.2 / 42.8 / 58% |
| spark-beta fq3 | 4 | 21.4 [21.4, 21.5] | 12.0 [12.0, 12.1] | 56.1 [55.8, 56.5] | 21.5 / 12.1 / 56% |
| spark-beta fq4 | 4 | 24.1 [23.9, 24.4] | 12.0 [12.0, 12.1] | 49.8 [49.2, 50.2] | 24.3 / 12.1 / 50% |

One Mac Q4_K sweep median rose to 79.9 ms, which explains the 119.3% outlier.
The longer check gave 93% for fq3 on one thread.

### Original fq4 rerun · Labs 159ad62

[Mac control](m1-pro-control.txt) · [Spark control](spark-control.txt)

| Machine | Threads | FITQ ms | Q4_K ms | Relative throughput (%) | 21 rounds (FITQ ms / Q4_K ms / relative) |
|---|---:|---:|---:|---:|---:|
| m1-pro-control | 1 | 140.7 [140.5, 141.9] | 63.4 [63.0, 68.1] | 44.9 [44.6, 48.5] | 141.2 / 63.0 / 45% |
| m1-pro-control | 4 | 47.6 [47.1, 48.0] | 17.9 [17.8, 18.7] | 37.8 [37.4, 39.4] | 47.4 / 17.7 / 37% |
| spark-control | 1 | 94.3 [93.6, 95.4] | 42.8 [42.8, 42.9] | 45.4 [45.0, 45.7] | 96.5 / 42.8 / 44% |
| spark-control | 4 | 30.7 [30.4, 31.0] | 12.1 [11.9, 12.1] | 39.2 [38.9, 39.8] | 31.0 / 12.1 / 39% |

### Historical baseline · PR #10

| Machine | Threads | fq4 ms | Q4_K ms | Relative throughput (%) | 21 rounds (fq4 ms / Q4_K ms / relative) |
|---|---:|---:|---:|---:|---:|
| m1-pro | 1 | 159.1 [147.9, 196.3] | 65.8 [64.1, 93.1] | 43.3 [40.4, 54.7] | 145.7 / 64.0 / 44% |
| m1-pro | 4 | 60.9 [51.1, 87.3] | 20.0 [18.8, 44.3] | 36.8 [32.5, 53.1] | 50.1 / 18.8 / 38% |
| spark | 1 | 94.5 [93.7, 95.5] | 42.9 [42.8, 42.9] | 45.4 [44.8, 45.8] | 94.5 / 42.6 / 45% |
| spark | 4 | 30.9 [30.7, 31.0] | 12.2 [12.2, 12.3] | 39.5 [39.4, 39.8] | 30.7 / 12.2 / 40% |

- [MacBook Pro log](m1-pro.txt) · Apple M1 Pro, 10 cores (8 performance), 16 GB, macOS 27.2.1, Apple Clang 21.
- [DGX Spark log](spark.txt) · GB10, 10 Cortex-X925 and 10 Cortex-A725 cores, Linux arm64, GCC 13.3. TensorFold remained loaded with 5.9 GiB available.

## Checks and method

Both machines passed the official FITQ vectors. Scalar and NEON outputs
matched bit for bit on six random shapes (digest prefix `ab203663be260416` for the original test and `2ef2aa32136f35b7` for the combined test).
This checks FITQ implementations against each other, not against Q4_K.

Each invocation skips one warm-up and measures five rounds per kernel.
Thread order alternates between invocations in successive pairs (1 then 4,
then 4 then 1). The updated runner times fq3, fq4 and Q4_K in that order. The original omits fq3. The final
check uses 21 measured rounds per kernel at one thread and then four.
The OS chose the cores. Background load and scheduling were uncontrolled,
so compare kernels within each machine and treat the ranges as descriptive.

## Reproduce

Use an ARM64 CPU with dot-product instructions, Bash, Git, a C11 compiler,
Python 3 and NumPy. No model download or CUDA setup is required.
From this directory in the PR checkout, regenerate the table rows with
`python3 summarize.py`.

To repeat the measurements, use a fresh directory for the original sources.
Keep the runner and summary script from this checkout. For the control, replace
the Labs revision below with `159ad62d150cb331915e059e5dfae05e2c2bde57`.
For PR #10 also replace the core revision with `3f4e21cc83daa12f2255952772c1c8b2ce5ebd54`.
The native core sources are identical at both revisions.

```bash
set -eo pipefail
scripts="$PWD"
work=$(mktemp -d)
git clone https://github.com/SKaiNET-developers/SKaiNET-labs.git "$work/labs"
git -C "$work/labs" checkout --detach 627e5c6a6f462a0101abce78f3f380f86aabac29
git clone https://github.com/SKaiNET-developers/SKaiNET.git "$work/core"
git -C "$work/core" checkout --detach d442358dbee4e86b4e2b7fe07be1811a60739860
runner="$work/labs/fitq-eval/native/benchmarks/arm"
mkdir -p "$runner"
cp "$scripts/run.sh" "$runner/"
python3 -m venv "$work/env"
"$work/env/bin/python" -m pip install numpy
PYTHON="$work/env/bin/python" bash "$runner/run.sh" "$work/core" | tee "$work/local.txt"
python3 summarize.py "$work/local.txt"
```

Record CPU, OS, compiler, available memory and background workloads alongside
the new log. The saved logs include host details. The Mac log combines the
five-pair run and the longer check.
