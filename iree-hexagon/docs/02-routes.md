# Routes to the NPU

![Four routes to the NPU](images/routes.svg)

Green: works or is in place. Yellow: exists, untested on this board. Red: has to be ported.

| Route | Models | Weights | On this board | Speed known for this chip |
| --- | --- | --- | --- | --- |
| GenieX (Qualcomm) | ready-made, e.g. Qwen3-8B | 4-bit | GenieX is unpacked; its ready-made models are untested | Qwen3-8B 8 to 9.5 tok/s, from the model card |
| llama.cpp NPU backend, also inside GenieX | GGUF, Q4_0 tested | 4-bit | **ran on 2026-11-01** | none measured |
| LiteRT-LM (Google, Qualcomm guide) | Gemma-4 E2B | 4-bit | untested; the guide needs a patched build and root | 25 to 28 tok/s on Qualcomm's own board |
| **IREE plugin** | any graph that exports to StableHLO | 16-bit float | does not run yet | none |

None of these speeds was measured on the VENTUNO Q.
The older Genie runtime will be deprecated soon, according to Qualcomm's model card. Use GenieX.

## Why take the IREE route at all

- It is the only one of the four that takes a **SKaiNET graph**. SKaiNET already exports StableHLO, and IREE already compiles it for the CPU ([`tinyllama-arm`](../../tinyllama-arm/) shows this on an Arm64 board).
- It covers models that are not LLMs: speech, vision, small classifiers.
- Everything except Qualcomm's SDK and drivers is open source.

## Why not for large LLMs yet

Each generated token reads all weights once.

| Llama-3.2-1B | Size |
| --- | --- |
| Q4_0, as on the board | 0.77 GB |
| 16-bit float, as the plugin needs | about 2.5 GB |

So the IREE route reads about three times as much per token. An open pull request adds 8-bit matrices ([#204](https://github.com/RooflineAI/iree-hexagon-plugins/pull/204)); it still leaves twice as much as 4-bit.

A single NPU session can address about 3.5 GB (llama.cpp documentation). The plugin's own limit is not checked, so stay well below that size.
