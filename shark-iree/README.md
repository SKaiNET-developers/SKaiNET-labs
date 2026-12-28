# SKaiNET and SHARK/IREE: direct execution against compiled

[![SKaiNET incubator project](https://img.shields.io/badge/SKaiNET-incubator-orange)](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html#_project_status)

[SKaiNET](https://github.com/SKaiNET-developers/SKaiNET) can run one Kotlin model in two ways: directly
on its own CPU kernels, or compiled through StableHLO and [IREE](https://iree.dev). This research
project asks **when each way is the right one, and how far the compiled one reaches** into the
hardware that the SHARK/IREE stack targets.

**Status:** architecture mapped, toolchain check passing, no SKaiNET measurements yet.

**Owner:** to be named (an incubator project needs one).

## Where SKaiNET fits

![SHARK/IREE architecture with SKaiNET's direct execution and compile legs](docs/shark-iree-skainet-architecture.svg)

Boxes with a tint are SKaiNET. Boxes without a tint are the original SHARK/IREE stack.

The untinted part is redrawn from the diagram "SHARK/IREE Architecture" in the README of
[nod-ai/iree-amd-aie](https://github.com/nod-ai/iree-amd-aie), under the Apache License 2.0 with LLVM
Exceptions. Its authors mark it as out of date. The SKaiNET part was added for this project. Details:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| | 1. Direct exec | 2. Compile |
|---|---|---|
| Entry point | `CpuExecutionContext` | `RecordingExecutionContext`, `HloGenerator` |
| What happens | Each op runs at once on the best registered CPU kernel | Ops are recorded to a `ComputeGraph` and exported as StableHLO |
| Uses IREE | No | Yes, compiler and runtime |
| Joins the SHARK/IREE stack | Never | At LinAlg, Arith, Tensor, SCF, without torch-mlir |
| Hardware | CPU only | Whatever the IREE build supports |

A recorded graph can also run on the direct leg, through `ComputeGraphExecutor` ("replay" in the
diagram).

## What is known already

| Claim | Evidence |
|---|---|
| Both legs can agree on a real model | [`tinyllama-arm`](../tinyllama-arm/): the same greedy token ids from both on a Cortex-A55 board |
| Exports run on IREE's `llvm-cpu` | SKaiNET's [changelog](https://github.com/SKaiNET-developers/SKaiNET/blob/develop/CHANGELOG.md) records runs on IREE 3.11 |
| StableHLO reaches LinAlg without torch-mlir | [Toolchain check](#toolchain-check) below |
| Exports run on a GPU | SKaiNET's documentation names Android through Vulkan. Not reproduced here |
| Exports run on AMD AIE | No evidence found |

## Research questions

The pass criteria are proposals, to be settled before the first measurement.

| # | Question | Pass | Result |
|---|---|---|---|
| 1 | Do both legs give the same numbers? | FP32 outputs agree within a tolerance fixed per model | Not measured |
| 2 | Which leg is faster on the same CPU, and from what model size? | Latency and peak memory for both, same machine and thread count, compile time stated separately | Not measured |
| 3 | Does the same `.mlir` run on a GPU through Vulkan? | Compiles, runs and passes question 1 | Not measured |
| 4 | Does entering through StableHLO cost anything against torch-mlir? | Same model through both entries, compared by dispatch count and latency | Not measured |
| 5 | Can an export reach AIE (`XCLBIN`)? | One dense layer compiles, or the blocking op is named | Not measured |

Every result needs the command that produces it, the hardware, and the SKaiNET and IREE versions. A
negative result counts.

## Toolchain check

This checks IREE, not SKaiNET: [`smoke/dense.mlir`](smoke/dense.mlir) is a hand-written dense layer with
ReLU. It needs Python 3 and runs from this directory.

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install iree-base-compiler==3.11.0 iree-base-runtime==3.11.0

iree-compile smoke/dense.mlir \
  --iree-input-type=stablehlo \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  -o dense.vmfb

iree-run-module --module=dense.vmfb --device=local-task \
  --function=main --input="1x2xf32=1,1"
```

Expected output: `1x3xf32=[6 0 6]`. Checked on 2026-12-28 on x86-64 Linux (2.3 GHz Xeon).

To see where StableHLO enters the stack, stop after IREE's input stage. The output has `linalg`,
`arith` and `tensor` ops, and no `stablehlo` ops:

```sh
iree-compile smoke/dense.mlir --iree-input-type=stablehlo --compile-to=input
```

With `--iree-hal-target-device=vulkan` in place of the two `local` and `llvm-cpu` flags and the CPU flag,
the same file also compiles. That module has not been run on a GPU.

## Next step

Replace the hand-written module with a real export, and run the same model on both legs (question 1).
That needs a Gradle build in this directory, on published SKaiNET artifacts. The export call is:

```kotlin
val module = HloGenerator.generate(model, sampleInput, target = "llvm-cpu")
```

## Not in scope

- Changes to SKaiNET Core. A finding that needs one becomes an issue there.
- SHARK's distributed runtime. It is in the diagram because it is in the original.
- The Arduino and Minerva exporters, which have their own projects: [`arduino`](../arduino/) and
  [`minerva`](../minerva/).

## License

MIT, see [LICENSE](LICENSE). Third-party material: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
