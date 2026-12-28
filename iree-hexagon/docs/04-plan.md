# The plan

Goal: one small SKaiNET graph runs on the VENTUNO Q's NPU and gives the right result.
Each step has a gate. If a gate fails, stop, write down why, and tell the user.

![Five steps with gates](images/plan.svg)

## Step 1: compile for v75 (build machine only)

1. Clone the plugin at `42316d3a40`; download the matching release `v0.0.20261223.023830` (176 MB).
2. Compile `examples/matmul/matmul.mlir` (32 x 32, 16-bit float):

       iree-compile examples/matmul/matmul.mlir -o matmul-v75.vmfb \
         --iree-hal-target-device=hexagon --iree-input-type=auto \
         --iree-hexagon-v=75 --iree-hexagon-features=+hvxv75,+hvx-length128b \
         --iree-opt-data-tiling=false --iree-stream-resource-min-offset-alignment=128

3. Compile the attention example the same way.
4. Read the Hexagon SDK's licence and tell the user what it allows.

**Gate 1:** both `.vmfb` files exist, and the NPU code inside is marked v75.
**Stop if** the compiler cannot produce v75 code. A bug report to Roofline is then the next move.

## Step 2: build the runtime for Linux and v75 (build machine only)

1. Build `libhexagon_dsp_skel.so` with `_HEXAGON_MV` 75 and `+hmxv75`.
2. Build `iree-run-module` for arm64 Linux, against glibc 2.39 or older (Ubuntu 24.04), linked to `libcdsprpc`.
   Use the snapdragon-toolchain image; keep the Android option working, so the change can go upstream.
3. Keep the changes as small patches in `patches/`.

**Gate 2:** both files build; the NPU library reports v75, the program reports arm64 Linux.
**Stop if** the matrix kernels use instructions v75 does not have. Then try once without the matrix unit (vector unit only): slower, but enough to prove the route.

Disk: check the free space before building; IREE with LLVM is large, but only the runtime is needed here.

## Step 3: first run on the board

Ask the user first. Work in one new folder in the home directory, no root, no installs.

1. Copy program, NPU library and `matmul-v75.vmfb`. Set `DSP_LIBRARY_PATH` to the library's folder.
2. `iree-run-module --list_devices` must show `hexagon://CDSP`.
3. Read the size of the on-chip memory (VTCM) and note it in `01-board.md`.
4. Run the 32 x 32 example, all inputs 1. Every output must be 32.
5. Run again with random inputs and compare with IREE on the CPU, then the attention example.

**Gate 3, go or no-go:** correct results in ten runs in a row, no NPU crash in the system log.
**Stop if** the NPU refuses the library and the reason is a signature or a system setting. Do not change the system to get around it.

## Step 4: one SKaiNET graph

SKaiNET already exports models to StableHLO, and IREE compiles them for the CPU: [`tinyllama-arm`](../../tinyllama-arm/) shows this on an Arm64 board.

1. Take a small MLP, then a small transformer, in 16-bit float.
2. Compile once for the CPU and once for v75, run both on the board, compare.

Expect version trouble: SKaiNET's exports were checked with IREE 3.11, and the plugin is on a much newer IREE.

**Gate 4:** the MLP within tolerance of the CPU result. Set the tolerance before the run; for 16-bit float, 1% relative error is a sensible start.

## Step 5: is it worth it?

1. Measure a real model of 100 to 500 million weights: CPU against NPU, same graph.
2. For an LLM, compare with llama.cpp on the NPU, same model in Q4_0.
3. Record speed, memory and accuracy, each from at least three runs.

**Gate 5, the user decides:** a plugin entry for SKaiNET, a contribution to Roofline, or stop.

## Independent of all this

- **Ask Roofline** whether Linux or v75 support is planned. Best done before step 2, because it may save that step. Nothing is posted without the user's approval.
- **Speed test with what is already on the board:** Llama-3.2-1B in Q4_0 through GenieX, CPU against NPU. Proposed to the user on 2026-12-28, not yet approved. It gives the figure that step 5 must beat.

## Risks

| Risk | Chance | Shows in | What then |
| --- | --- | --- | --- |
| v75 lacks something the matrix kernels need | medium | step 2 | vector unit only, or adapt the kernels |
| Smaller on-chip memory than 8 MiB | medium | step 3 | set the compiler flag |
| The board's FastRPC behaves differently from Android's | medium | step 3 | compare with llama.cpp's NPU backend, which runs on this board |
| SDK licence forbids shipping the NPU library | unknown | step 1 | keep it private, or let users build it |
| The plugin changes daily | high | always | stay on the pinned commit until gate 3 |
| 16-bit float overflows in some models | known for Gemma-3-270M | step 5 | choose another model |

The chances are estimates, not measurements.
