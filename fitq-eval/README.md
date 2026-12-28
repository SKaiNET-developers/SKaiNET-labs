# FITQ 2.0 evaluation

[![SKaiNET incubator project](https://img.shields.io/badge/SKaiNET-incubator-orange)](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html#_project_status)

Is [FITQ 2.0](https://github.com/Morrowmake/fitq) worth supporting on SKaiNET's CPU path? This project
answers that before SKaiNET Core changes. FITQ stores one weight as several tensors (trellis-coded
streams, row scales, signs), which a SKaiNET `TensorView` cannot express today.

**Owner:** to be named (an open question of the PRD; an incubator project needs one).

## Status

| Question | Pass | Result |
|---|---|---|
| Is decoding correct? | All official FITQ vectors match | **Yes**, see below |
| Is it fast enough? | Native `fq4` reaches 50% of native Q4_K decode speed | **Kernel: yes on x86**, on one core. **Updated ARM fq4** clears 50% on M1 Pro and on one Spark thread, reaching 49.8% on four Spark threads. Full decode remains unmeasured. See [Speed](#speed) |
| Does it save memory? | No more than Q4_K, no full FP32 copy | Not measured |
| Are the answers as good? | No larger output error, no lower token agreement than Q4_K | Not measured |

The Kotlin decoder is scalar, reads whole tensors into the heap and is the correctness reference. The
native kernel in `native/` is separate, and is not connected to SKaiNET yet.

## What the decoder is checked against

```
./gradlew test
```

This needs JDK 21 or later and nothing else: the vectors are in the repository. The results do not
depend on the hardware.

- **Official vectors** (`vectors_v2` at FITQ commit `ee2a20dc32`), the single-shard and the sharded
  checkpoint: all six storage kinds and all 15 codes. The decoded values have the published SHA-256, in
  the stored basis and in the model's own basis, so they are equal bit for bit.
- **Official end-to-end vectors**, 256 x 512 with 128-wide rotations, all 15 codes: INT8 activations,
  block scales, block sums and integer dot products are equal; the signed form (`q - 128`) as well. The
  FP32 outputs are within FITQ's own tolerance, 2^-22 of the largest value.
- **Every ring length each code allows**, against FITQ's independent reader. The official vectors have
  six of the short ones. `scripts/ring-vectors.py` generates the file.
- **Refusals:** version 1, other snapshots, unknown required features, FITQ 1.0 codes, partial and
  trimmed checkpoints, a changed manifest, and a single flipped bit in a weight.
- **The stored `unit` is used**, checked with a weight whose `unit` is not the default of its code.

`U32` tensors reach the decoder unchanged through the SafeTensors reader of SKaiNET 1.0.0-beta01.

## Speed

`native/` has `fq3` and `fq4` matrix-vector products with INT8 activations in C: AVX-512 VNNI, AVX2, ARM NEON with
dot product, and plain C. It reads the weight parts where they are, without a copy or an expansion to
FP32, and picks the kernel at run time. The Xeon timings below use the original `fq4`. The ARM comparison includes the updated four-row NEON kernel and `fq3`.

```
cd native
./build.sh path/to/SKaiNET      # Linux or macOS, needs a C compiler
python3 test.py                 # needs NumPy
./build/bench_shipped_1t        # one core
./build/bench_shipped_4t        # four threads: only on a machine with at least four free cores
```

The benchmark runs every attention and MLP matrix of Qwen3-1.7B once, 1.41 billion weights, which is one
token's worth of matrix products. It includes the rotations and the activation quantization. Measured on
2026-12-27, one core of a 2.3 GHz Xeon cloud machine, GCC 13.3, median of 5:

| Kernel | ms | Against the first row |
|---|---:|---:|
| Q4_K, SKaiNET source at `3f4e21cc` with its own build flags | 493 to 509 | 100% |
| `fq4`, AVX2 | 196 to 201 | about 250% |
| `fq4`, AVX-512 VNNI | 138 to 139 | about 360% |

**Most of this lead is not FITQ's.** SKaiNET's Q4_K kernel has hand-written code for ARM and wasm, but not
for x86, where it is also built without AVX flags. Against an experimental AVX2 version of the same Q4_K
kernel, which is not in this repository, `fq4` with AVX2 is about equally fast (188 to 192 ms for both). The compiler
matters too: with Clang 18 the shipped Q4_K takes 391 ms.

On Apple M1 Pro and DGX Spark CPUs, that first NEON `fq4` reached 43–45% of shipped Q4_K throughput
with one thread and 37–40% with four (median paired ratios, rounded). The updated `fq4` reached 75.1% and 57.1% on M1 Pro
and 58.0% and 49.8% on Spark (one and four threads respectively). The new `fq3`
reached 93.6% and 75.3% on M1 Pro and 69.6% and 56.1% on Spark. See the
[ARM measurements and reproduction steps](native/benchmarks/arm/README.md).
These kernel timings leave end-to-end tokens per second in SKaiNET open.

`test.py` checks every kernel against the official end-to-end vectors: INT8 activations, block sums and
integer dot products are equal, and the FP32 outputs are within FITQ's 2^-22. On random weights in six
shapes, all kernels give the same bits, on x86 and on ARM.

## What is not here

- Native kernels for codes other than `fq3` and `fq4`, a SKaiNET `TensorView` over the weights and any memory number.
- Unrotated weights in the INT8 forward pass. The specification calls their arithmetic A16 and does not
  define it. They decode correctly.
- The check of a shard's own SHA-256, which covers padding too. Each tensor's SHA-256 is checked on read.
- FITQ 1.0, drafter models, and reading a folder through `config.json`.

## Layout

| File | Contents |
|---|---|
| `FitqCode.kt` | The 15 codes and their constants |
| `RingDecoder.kt` | Trellis ring to code values |
| `Hadamard.kt` | Rotation and sign vectors |
| `FitqManifest.kt` | Manifest parsing, digests and refusals |
| `FitqCheckpoint.kt` | A folder, through SKaiNET's `StreamingSafeTensorsReader` |
| `ActivationReference.kt` | The specified INT8 forward pass, as a reference for kernels |
| `native/` | The `fq3` and `fq4` kernels in C, their tests and the comparison with Q4_K |

## License

MIT, see [LICENSE](LICENSE). Parts are derived from FITQ (Apache-2.0) and the test vectors are CC BY 4.0:
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
