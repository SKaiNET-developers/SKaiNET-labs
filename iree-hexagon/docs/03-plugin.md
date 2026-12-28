# The IREE plugin

[RooflineAI/iree-hexagon-plugins](https://github.com/RooflineAI/iree-hexagon-plugins), Apache-2.0, experimental, very active. Read at commit `42316d3a40` (2026-12-22).

| Part | Runs on | Task |
| --- | --- | --- |
| Compiler plugin | laptop (x86-64) | turns StableHLO into NPU code, packed into a `.vmfb` file |
| Runtime driver (HAL driver `hexagon`) | board CPU | loads the `.vmfb`, manages memory, sends work to the NPU |
| `libhexagon_dsp_skel.so` | NPU | receives the work, runs it on the vector (HVX) and matrix (HMX) units |

The CPU side talks to the NPU through Qualcomm's FastRPC, the same driver GenieX uses.

Not in IREE itself yet: parts are being moved there, but that driver [cannot run a model](https://github.com/iree-org/iree/pull/25477). Use the plugin repository.

## What has to change

![What is there and what is missing](images/gap.svg)

Green: works or is in place. Yellow: exists, untested on this board. Red: has to be ported.

| Topic | Plugin today | Board | Where to change |
| --- | --- | --- | --- |
| Compiler target | flags for v79 | v75 | only flags: `--iree-hexagon-v=75 --iree-hexagon-features=+hvxv75,+hvx-length128b` |
| On-chip memory (VTCM) | 8 MiB assumed | **unknown** | flag `--iree-hexagon-vtcm-capacity-bytes`; the runtime asks the chip itself |
| NPU library | built with `-mv79` | v75 | `cmake/HexagonToolchain.cmake:44`, `_HEXAGON_MV "79"`; the SDK paths below it use the same variable |
| Matrix kernels | `+hmxv79` | v75 | `plugins/runtime/hexagon/dsp/ukernel/hmx/CMakeLists.txt:31` |
| CPU side | Android, NDK r28c | Ubuntu arm64 | `CMakeLists.txt` and `plugins/runtime/hexagon/CMakeLists.txt`, option `IREE_HEXAGON_ANDROID_BUILD`; build script `build_tools/cmake/build_and_package.sh` |
| FastRPC library | the SDK's `android_aarch64/libcdsprpc.so` | `libcdsprpc.so.1` | `cmake/HexagonSDK.cmake:57` |

A search of the driver's sources found no Android logging or system-property calls. The Android ties seem to be in the build files. That is a good sign, not a proof.

The compiler has some code for versions before v79, for example another way to do 16-bit multiply-add on v75, with tests.
In the plugin's tests, v75 appears only in the compiler's text tests, never on a device.

## Shortcuts

- **The compiler need not be built.** Releases contain it for x86-64 Linux together with the Android runtime (one 176 MB file, for example `v0.0.20261223.023830`).
- **A Linux toolchain exists.** llama.cpp builds its NPU backend for "ARM64 Linux" with a Docker image of [snapdragon-toolchain](https://github.com/snapdragon-toolchain) that contains the Hexagon SDK. Docker is on the laptop.
- **The SDK needs no login:** the plugin's build downloads version 6.4.0.2 from the same project. **Its licence has not been read.**

## What the plugin's tests cover

All on an Android phone with v79, all in 16-bit float: SmolLM2-135M, Qwen3-4B, Gemma-3-4B, Gemma-4 E2B, Phi-4-mini, Llama-3.2-3B, ResNet-50 and more.
Smaller siblings (Qwen3-0.6B, Llama-3.2-1B) are set up but skipped by default. Qwen3-ASR-0.6B is marked as failing on accuracy.
The current pass state of the whole list was not checked.

Pull request #204 names one speed, for Qwen3-0.6B in 8-bit on their phone: 738 ms, and 301 ms with a follow-up. It does not say how many tokens that covers.
