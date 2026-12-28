# The board

Checked on 2026-12-28 over SSH as the normal user `arduino`, reading only.

| Item | Found |
| --- | --- |
| Board | Arduino VENTUNO Q; device tree `arduino,monza`, `qcom,qcs8300` |
| Chip | QCS8275 (sold as Dragonwing IQ-8275) |
| CPU | 4 x Cortex-A78C, 4 x Cortex-A55 |
| NPU | Hexagon **v75**, about 1.5 GHz in the old logs |
| OS | Ubuntu 24.04.5, kernel `6.8.0-1089-qcom` |
| Memory | 14 GB visible, 13 GB available, no swap |
| Disk | 55 GB, 16 GB free |
| Reserved DMA memory (CMA) | 164 MB |

## NPU driver: ready

| Check | Result |
| --- | --- |
| Kernel module `fastrpc` | loaded |
| NPU firmware `cdsp0.mbn` | running |
| `/dev/fastrpc-cdsp` | present, group `fastrpc` |
| User `arduino` | member of `fastrpc` and `render`, so root should not be needed |
| `libcdsprpc.so.1`, `cdsprpcd` | installed (package `qcom-fastrpc1` 1.0.15), service running |
| Qualcomm QNN packages | not installed; 2.49.0 is offered by the configured Ubuntu package source |

## What already ran on the NPU

The board holds results of tests from 2026-11-01: GenieX 0.10.0 with its llama.cpp backend, model LFM2.5-350M in Q4_0.
Figures: [`evidence/npu-tests-2026-11-01.md`](../evidence/npu-tests-2026-11-01.md).

- The NPU really did the work: 2,240 profiled operations in one run, 5,347 in another, architecture reported as 75.
- Same 16-token answer as the CPU to "2 + 2".
- The strict comparison **failed**: 4 of 5 prompts were outside its limits, and for one of them the NPU chose another next token, where the CPU's first two choices were nearly equal.
- `libOpenCL.so.1` is missing system-wide. The tests used a copy of their own.
- **No usable speed**: the runs were tiny and had detailed logging on.

**Lesson for this project:** compare NPU results with a tolerance, never bit for bit.

Models on the board: Llama-3.2-1B-Instruct in Q4_0 (0.77 GB), two BitNet files, and LFM2.5-350M in Q4_0.
