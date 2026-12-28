# Sources

Read on 2026-12-28. Versions move fast here: check the plugin and the IREE pull requests again before starting.

## Pinned versions

| What | Version |
| --- | --- |
| iree-hexagon-plugins | commit `42316d3a402b1255c4896d7e58c74b95e1b42869`, release `v0.0.20261223.023830` |
| its IREE | `34dd85e355401b91cb621d7a294696dafdf15985` |
| its hexagon-mlir (iree-org fork) | `79d3df901d9e34fbe79bc9d7a982af31eeba8523` |
| Hexagon SDK used by the plugin | 6.4.0.2, tools 19.0.04 |
| GenieX on the board | 0.10.0 |

## Links

- Plugin: [repository](https://github.com/RooflineAI/iree-hexagon-plugins), [8-bit matrices, #204](https://github.com/RooflineAI/iree-hexagon-plugins/pull/204)
- IREE: [runtime part 1, #25188](https://github.com/iree-org/iree/pull/25188) (merged), [runtime part 2, #25477](https://github.com/iree-org/iree/pull/25477) (open), [compiler target, #25405](https://github.com/iree-org/iree/pull/25405) (merged)
- An out-of-tree IREE plugin for another NPU, as a pattern: [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie)
- Qualcomm: [hexagon-mlir](https://github.com/qualcomm/hexagon-mlir) (lists v73, v75, v79, v81 as tested), [GenieX](https://github.com/qualcomm/GenieX), [Qwen3-8B](https://huggingface.co/qualcomm/Qwen3-8B), [Gemma on the IQ-8275](https://dragonwingdocs.qualcomm.com/blogs/gemma-litert-lm-on-iq8)
- llama.cpp on the NPU: [overview](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md), [Linux build](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/linux.md)
- In this repository: [`tinyllama-arm`](../../tinyllama-arm/) (SKaiNET to IREE on the CPU)

## How sure is what

| Statement | Basis |
| --- | --- |
| Board facts, driver state | read on the board |
| The NPU runs a Q4_0 model through llama.cpp | logs of 2026-11-01 on the board; not repeated |
| Plugin files to change, flags, tests | read in the source; nothing was built |
| Speeds of Qwen3-8B and Gemma-4 E2B | Qualcomm's pages; not measured on this board |
| The port is feasible | judgement, to be settled by gate 3 |
