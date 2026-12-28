# Should the FITQ kernels be backported to SKaiNET?

Written on 2026-12-27, after the native `fq4` kernel was merged (PR #9). Updated on 2026-12-28 with the
second set of kernels (branch `feature/fitq-faster-kernels`, commit `711f47b`).

**Short answer: speed no longer rules it out, but one more measurement should come first.** On an
Apple M4 Pro the new NEON kernels reach 78 to 79% (`fq3`) and 63% (`fq4`) of the speed of SKaiNET's
Q4_K kernel on one core, above the 50% pass mark in the [README](README.md). The first `fq4` kernel
reached 37%. The new kernels are not timed on any other ARM machine yet, and the published 3-bit model
also needs an `fq6` kernel, which does not exist.

Each section says whether its content was measured or reasoned. Reasoned parts are not verified.

## Speed on ARM (measured)

One token's worth of Qwen3-1.7B matrix products, 1.41 billion weights, with `native/bench.c`. Median
of 7 rounds, three runs each.

| Kernel | 1 thread, ms | Against Q4_K | 4 threads, ms | Against Q4_K |
|---|---:|---:|---:|---:|
| Q4_K, SKaiNET 1.0.0-beta01 | 37.4 to 37.7 | 100% | 10.6 to 10.8 | 100% |
| `fq4`, first NEON kernel (PR #9) | 99.4 to 102.7 | 37 to 38% | 32.2 to 32.7 | 33 to 34% |
| `fq4`, second NEON kernel | 59.2 to 59.7 | 63% | 18.9 to 19.0 | 56 to 57% |
| `fq3`, second NEON kernel | 47.5 to 48.1 | 78 to 79% | 16.0 to 16.2 | 66 to 67% |

- The first kernel was timed on 2026-12-27 and the second on 2026-12-28. The Q4_K row is from the second
  day. On the first day Q4_K took 37.5 to 38.2 ms and 10.8 to 10.9 ms, so the two days compare.
- Machine: Apple M4 Pro (10 performance and 4 efficiency cores), Apple clang 21, on AC power, with a
  background load of about 2 on the first day and about 3 on the second.
- SKaiNET sources: tag `1.0.0-beta01`, commit `d442358d`, built with the flags of its
  `CMakeLists.txt`. The x86 numbers in the README were taken against `3f4e21cc`.
- Both kernels include their INT8 activation quantization. `fq4` also includes its rotations.
- The weights are random. This is the kernel alone, not tokens per second in SKaiNET.
- Correctness holds: `native/test.py` passes for the scalar and NEON kernels of `fq3` and `fq4`. They
  match the official FITQ vectors within 2^-22 and agree bit for bit on six random shapes.
- Other ARM machines have only the first `fq4` kernel so far. It reached 43 to 45% of Q4_K with one
  thread and 37 to 40% with four on an Apple M1 Pro and on the DGX Spark CPU, see
  [native/benchmarks/arm](native/benchmarks/arm/README.md).

To repeat it:

```
cd native
./build.sh path/to/SKaiNET
python3 test.py
./build/bench_shipped_1t 7
./build/bench_shipped_4t 7
```

The x86 result in the README points the other way: `fq4` was 2.5 to 3.6 times faster than the Q4_K
kernel SKaiNET ships, and level with an experimental AVX2 version of it. That was not rerun here.

## Why FITQ is slower than Q4_K on ARM (reasoned from the code, not profiled)

FITQ has to compute each weight before it can use it. Q4_K stores its weights ready to use. The table
is for the first `fq4` kernel.

| Step, per 16 weights | Q4_K | `fq4`, first kernel |
|---|---|---|
| Get the 4-bit codes | one load, then a mask or a shift | table lookup, two 32-bit vector multiplies, about 8 mask, shift and add steps |
| Multiply with activations | one dot-product instruction | one dot-product instruction |
| Accumulate | stays in a register | loaded from and stored to memory each time |
| Total | about 3 vector operations | about 15 vector operations |

- The format is the cause. `fq4` is trellis-coded: the file holds a state stream, and each weight is
  rebuilt by multiplying the state with two constants and adding nibbles of the result.
- Q4_K reads about 21 GB/s on one core here, so it is close to the memory limit. `fq4` reads slightly
  fewer bytes but is limited by computation.
- The rotations touch only the input and output vectors and are small next to the matrix.
- On x86 the picture differs for two reasons. AVX2 has no single dot-product instruction, which makes
  Q4_K dearer, and its 256-bit registers let `fq4` decode two rows per step. NEON is 128 bits wide and
  has the dot-product instruction.

The second NEON kernel removes the avoidable part of this. It works on four rows at a time, so a vector
shares its constant and its activations, and it keeps the sums of a tile in registers. `fq3` is faster
than `fq4` because it needs one multiply per trellis state where `fq4` needs two, and reads one extra
bit per weight where `fq4` reads two. The multiply itself comes from the format, so a gap to Q4_K
remains.

## Memory (computed from the formats and the published results, not measured)

| What | FITQ 4-bit | Q4_K / Q4_K_M | Difference |
|---|---:|---:|---:|
| The benchmark's matrices, 1.41 billion weights | 705 MB | 793 MB | FITQ 11% smaller |
| Whole Qwen3-1.7B on disk | 1252.85 MB | 1282.44 MB | FITQ 2% smaller |
| Scratch per matrix product, widest layer | about 31 KB | about 6 KB | negligible |

- `fq4` is 4 bits per weight plus one scale per row. Q4_K is 4.5 bits, because each block of 256
  weights carries its own scales.
- For the whole model the gap is 2%, because both files hold other tensors at higher precision. The
  GGUF figure includes its tokenizer and metadata, the FITQ figure counts weight shards only.
- Both kernels read the weights where they are, without a full-precision copy.
- Peak memory in SKaiNET is not measured. The Kotlin decoder in this project reads whole tensors into
  the heap, and there is no `TensorView` over FITQ weights, so a SKaiNET run today would need much more.

## Where FITQ has an advantage (measured by the evaluation in `../fitq`)

Quality on Qwen3-1.7B, from [`../fitq/results/qwen3-1.7b`](../fitq/results/qwen3-1.7b/README.md):

| Recipe | Size, MB | Forward KL | Confident answers changed | Perplexity increase |
|---|---:|---:|---:|---:|
| FITQ 4-bit | 1,269 | 0.038 | 136 | +3.7% |
| GGUF Q4_K_M | 1,282 | 0.107 | 495 | +10.0% |
| FITQ 3-bit | 1,093 | 0.153 | 855 | +13.6% |
| GGUF Q3_K_M | 1,073 | 0.430 | 2,791 | +31.6% |

- **Tight memory, around 3 bits.** At about 1.1 GB, FITQ is far closer to the original model than
  Q3_K_M. This is the strongest case.
- **Quality before speed.** At 4 bits FITQ changes about a quarter as many confident answers as
  Q4_K_M at the same size.
- **x86 today.** `fq4` is ahead of the Q4_K kernel SKaiNET ships for x86. A hand-written x86 Q4_K
  kernel would remove most of that lead.

Three things weaken the case:

- The GGUF files were made without an importance matrix, while FITQ used its calibration set.
- The GGUF comparison is for 16-bit activations, while the kernel timed here uses INT8 activations.
  FITQ's own simulated INT8 runs show almost no loss (forward KL 0.1527 at 3 bits and 0.0384 at
  4 bits), so this matters less than the missing calibration.
- Q5_K and Q6_K are better than Q4_K and may be about as fast as `fq4` on ARM. That comparison was not
  run.

## The published 3-bit checkpoint (read from its manifest)

[SKaiNET-developers/Qwen3-1.7B-FITQ-3bit](https://huggingface.co/SKaiNET-developers/Qwen3-1.7B-FITQ-3bit)
is public since 2026-12-27. Its weight shard is 1,076.69 MB:

| Tensors | Code | Weights | Size, MB |
|---|---|---:|---:|
| 196 attention and MLP matrices | `fq3`, 3 bits | 1.41 billion | 528 |
| Output head | `fq6`, 6 bits | 311 million | 233 |
| Token embeddings | `int8row`, 8 bits | 311 million | 311 |

- The second set of kernels covers its 196 core matrices with `fq3`. The output head still needs an
  `fq6` kernel, which does not exist. It is one more large matrix product per token, and
  `native/bench.c` does not include it.
- Half of the file is the vocabulary table, stored twice. The original model ties the embeddings and
  the output head, and FITQ stores them as two tensors in two codes. Going from 4 to 3 bits in the
  core saves 176 MB, while the two vocabulary tensors take 544 MB.
- The model card says that native SKaiNET inference with FITQ has not been validated.

## Edge devices (reasoned)

FITQ fits two cases there. On a device short of memory, `fq3` gives a model 190 MB smaller than
Q4_K_M, with lower precision than Q4_K_M and far higher precision than Q3_K_M. On a device with room,
`fq4` gives much higher precision than Q4_K_M at the same size.

- On the M4 Pro the cost in time per token is about 1.3 times for `fq3` and 1.6 times for `fq4` on one
  core. That also costs battery and heat.
- An M4 Pro is not an edge device. On small cores memory is slower, which could narrow the gap, and
  the multiplies FITQ needs are slower too, which could widen it.

## IREE and GPUs (reasoned, with IREE's documentation)

A GPU suits FITQ better than an ARM CPU: the decode is plain integer work per weight, which runs well
in parallel, and GPU memory is the scarce resource on a small device.

| Approach | Memory at run time | Effort | Risk |
|---|---|---|---|
| Decode once at load into 16-bit weights | full 16-bit size, only the download is small | low | none, but the memory saving is lost |
| Decode in the graph with ordinary integer operations | packed weights plus one decoded layer | medium: the StableHLO export emits the decode | IREE may not fuse decode and matmul, so each token pays a full decode |
| Hand-written GPU kernel through IREE's custom dispatch | packed weights only | high: one shader per target | IREE calls the mechanism very early, and its Vulkan interface is not version-stable |

- IREE loads parameters from IRPA, safetensors and GGUF files. FITQ shards are safetensors with `U32`
  tensors, so they may load unchanged as integer tensors. This was not tried.
- IREE reads the bytes of a quantized file but does not interpret the quantization, so the decode has
  to come from SKaiNET.

Sources: [IREE parameters guide](https://iree.dev/guides/parameters),
[IREE custom dispatch samples (mirror)](https://opensecura.googlesource.com/3p/openxla/iree/+show/HEAD/samples/custom_dispatch/README.md).

## Amlogic chips (general knowledge, not checked for a specific chip)

The Mali GPU and the NPU have no memory of their own. CPU, GPU and NPU share the system RAM and its
bandwidth.

- The size saving counts once, for the whole device.
- A copy of the weights from a CPU buffer into a GPU buffer would cancel it. The weights have to be
  shared or mapped once.
- The NPU runs a fixed set of INT8 or INT16 operations and cannot do the trellis decode. Decoding to
  INT8 at load doubles the size against 4 bits.

The realistic FITQ targets on these chips are the CPU kernel and the Mali GPU through Vulkan.

## Recommendation

1. Time the second set of kernels on the M1 Pro and the DGX Spark, with
   [native/benchmarks/arm](native/benchmarks/arm/README.md), and on one real target device, for
   example a Pixel 8a or the SL2610 board.
2. If they stay above 50% there, plan the backport, starting with `fq3`.
3. Write and time an `fq6` kernel, which the output head of the published checkpoint needs.
4. Repeat the quality comparison against a calibrated GGUF.
5. For IREE, start with decoding at load as a correctness reference. Then try the decode in the graph
   on one layer, and measure its cost per token on a real GPU.

## Open questions

- Speed of the second set of kernels on any ARM machine other than the M4 Pro, on small ARM cores,
  and with more than four threads.
- Speed of an `fq6` kernel on any hardware.
- Peak memory and tokens per second in SKaiNET.
- Whether IREE fuses an integer decode into the following matrix product.
- Which Amlogic chip is the target. The GPU differs a lot between them.
