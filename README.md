# SKaiNET-labs

[![SKaiNET incubator project](https://img.shields.io/badge/SKaiNET-incubator-orange)](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html#_project_status)

SKaiNET projects incubator — experiments and applied projects built on
[SKaiNET](https://github.com/SKaiNET-developers/SKaiNET), graduated here once they carry
reproducible results.

**Incubator** is a project status of SKaiNET: the projects here belong to SKaiNET, but they are
provided as they are. They have no release and no compatibility from one commit to the next, they
are not in the SKaiNET BOM, and a project may be removed. What a project must have to be here, and
what it takes to become an official part of SKaiNET, is written in
[Stability levels and project status](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html).

## Projects

### [`tinyllama-arm/`](tinyllama-arm/) — TinyLlama on a 2 GB Cortex-A55, in pure Kotlin

TinyLlama-1.1B (GGUF Q4_K_M) on a Synaptics Astra SL2619 (2× Cortex-A55, 1.92 GB RAM, no swap):
Kotlin/Native board binary, hand-written Neon kernels benchmarked head-to-head against Arm's
KleidiAI, and an independent StableHLO→IREE compiled path that cross-checks it. Every number is
tagged, logged, and reproducible on Arm64 hardware you already own — start with the
[reproduction ladder](tinyllama-arm/README.md#try-it--the-reproduction-ladder).

### [`minerva/`](minerva/) — secure-MCU export through libminerva

Exports static MLP graphs from SKaiNET to a libminerva project bundle (encrypted, integrity-verified
inference on microcontrollers down to the ATmega328P), with a dry-run sample and an optional host
verification run against a libminerva checkout. Moved here from SKaiNET core (`skainet-compile-minerva`,
last published in 0.68.0) and incubating: start with
[getting started](minerva/docs/getting-started.adoc).

### [`arduino/`](arduino/) — Arduino C/C++ generation

Generates a standalone Arduino library with static memory allocation from a SKaiNET model. Moved
here from SKaiNET core (`skainet-compile-c`, last published in 0.68.0). **Not numerically verified:**
the generated code for a dense layer with ReLU returns 15 wrong scores of 27 on a host, so every
export is refused unless the caller opts in. Start with the
[known defects](arduino/README.md#known-defects).

### [`fitq-eval/`](fitq-eval/) — is FITQ 2.0 worth supporting on the CPU path?

Evaluates the [FITQ 2.0](https://github.com/Morrowmake/fitq) weight format on published SKaiNET
artifacts, before SKaiNET Core changes for it. The scalar decoder matches all official vectors.
Speed, memory and answer quality against Q4_K are **not measured yet**: see the
[status table](fitq-eval/README.md#status).

### [`shark-iree/`](shark-iree/) — direct execution against compiled, on the SHARK/IREE stack

Asks when SKaiNET's direct CPU execution is the right way to run a model and when the compiled
way through StableHLO and [IREE](https://iree.dev) is, and how far the compiled way reaches into
the hardware the SHARK/IREE stack targets. The architecture is mapped and an IREE toolchain check
is included. **No SKaiNET measurements yet:** see the
[research questions](shark-iree/README.md#research-questions).

### [`iree-hexagon/`](iree-hexagon/) — SKaiNET on the Arduino VENTUNO Q's NPU, through IREE

Asks whether a SKaiNET graph can run on the Hexagon NPU of the
[Arduino VENTUNO Q](https://docs.arduino.cc/hardware/ventuno-q) through an IREE plugin that lives
outside the IREE source tree. The board is checked and the port of an existing plugin is planned in
five steps with gates. **Plan only, nothing is built yet:** start with
[the plan](iree-hexagon/docs/04-plan.md).

## License

MIT — see [LICENSE](LICENSE). Individual projects carry their own third-party notices.

---

*Arm and Neon are registered trademarks or trademarks of Arm Limited (or its subsidiaries or
affiliates) in the US and/or elsewhere.*
