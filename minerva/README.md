# Minerva secure-MCU export for SKaiNET

Exports a supported [SKaiNET](https://github.com/SKaiNET-developers/SKaiNET) compute graph to a
project bundle for [libminerva](https://github.com/kavishka-dot/libminerva), an encrypted,
integrity-verified inference runtime for microcontrollers down to the ATmega328P.

**Status: incubating.** This code was the `skainet-compile-minerva` module of SKaiNET core until
0.68.0 and moved here with its history. It is no longer published to Maven Central;
`sk.ainet.core:skainet-compile-minerva:0.68.0` is the last published version. libminerva itself
has had no upstream activity since May 2026, so treat this exporter as an experiment, not a
supported deployment path.

## Scope

Phase one, JVM only: static sequential MLP graphs, Q8 quantization, the ATmega328P target. The
pipeline validates the graph, lowers it to a Minerva intermediate model, writes the `model.npz`
compiler input, optionally calls the libminerva compiler, packages host and firmware harnesses with
a fingerprinted manifest, and optionally runs host verification.

## Quick start

Needs JDK 21 or newer. No libminerva checkout is required for the dry run.

```sh
cd minerva
./gradlew check                          # 46 tests
./gradlew runMinervaTinyMlpSample        # dry validation through NPZ generation
./gradlew runMinervaSecureMcuExamples -Pminerva.example=sensor-classifier
```

Without a compiler script the samples report `Export status: FAILED` after a successful dry
validation: the compiler prerequisite is missing on purpose. To run the full path, including CMake
and CTest host verification, against a libminerva checkout (Python 3 with NumPy, CMake, a C
compiler):

```sh
./scripts/run-real-runtime-profile.sh /path/to/libminerva
```

## Documentation

- [Getting started](docs/getting-started.adoc): first dry run, the examples, the real runtime
- [Export how-to](docs/export-how-to.adoc): every option, metadata key and troubleshooting case
- [How Minerva export fits](docs/explanation.adoc): relation to StableHLO and Arduino/C99 export

## Build notes

SKaiNET comes from Maven Central, pinned in [`gradle/libs.versions.toml`](gradle/libs.versions.toml).
To test against an unreleased SKaiNET, place a checkout next to this repository and add
`-PuseLocalSkainet=true`.

## License

MIT, see [LICENSE](LICENSE). Third-party components: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
