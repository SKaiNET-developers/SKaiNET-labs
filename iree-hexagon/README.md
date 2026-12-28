# SKaiNET on the VENTUNO Q's NPU, through IREE

[![SKaiNET incubator project](https://img.shields.io/badge/SKaiNET-incubator-orange)](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html#_project_status)

Can a SKaiNET graph run on the Hexagon NPU of the Arduino VENTUNO Q, using an IREE plugin that lives outside the IREE source tree?

**State, 2026-12-28: plan only.** Nothing is built or installed, and this work changed nothing on the board. The AVX2 and ARM work on SKaiNET's native CPU kernels comes first.

**Owner:** to be named (an incubator project needs one).

**Short answer:** probably yes. [RooflineAI/iree-hexagon-plugins](https://github.com/RooflineAI/iree-hexagon-plugins) already is such a plugin.
It targets Android phones with NPU version v79. The board has Ubuntu and v75, so the work is a **port**, not a new plugin.

![From a SKaiNET graph to the NPU](docs/images/pipeline.svg)

Green: works or is in place. Yellow: exists, untested on this board. Red: has to be ported.

## Read in this order

1. [The board](docs/01-board.md): what was checked, and what already ran on the NPU
2. [Routes to the NPU](docs/02-routes.md): GenieX, llama.cpp, LiteRT-LM, IREE, and when to use which
3. [The IREE plugin](docs/03-plugin.md): how it works, what is missing, the exact files to change
4. [The plan](docs/04-plan.md): five steps, each with a pass condition and a reason to stop
5. [Sources](docs/05-sources.md): links, versions, and what is measured, documented or only assumed

`evidence/` holds the figures of the NPU tests found on the board.

## Recommendation

- **Chat with an LLM on the board now:** GenieX or llama.cpp. Both use 4-bit weights.
- **SKaiNET's own models on the NPU:** this plugin, small models first. It multiplies matrices only in 16-bit float on the matrix unit today, which is too heavy for larger LLMs.

## Continue here

Start Claude Code in this folder with:

> Read README.md and docs/. Carry out step 1 of docs/04-plan.md and stop at its gate. Ask me before you install anything, download more than 1 GB, or connect to the board.

## License

MIT, see [LICENSE](LICENSE). Third-party material: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
