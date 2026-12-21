# Arduino C/C++ generation for SKaiNET

Generates a standalone Arduino library (C++ source, header, example sketch, `library.properties`)
with static memory allocation from a [SKaiNET](https://github.com/SKaiNET-developers/SKaiNET) model.

**Status: incubating, and not numerically verified.** This code was the `skainet-compile-c` module
of SKaiNET core until 0.68.0 and moved here with its history
([SKaiNET#1735](https://github.com/SKaiNET-developers/SKaiNET/issues/1735)). It is no longer
published to Maven Central; `sk.ainet.core:skainet-compile-c:0.68.0` is the last published version.
There is no target board, deployment owner or application behind it today. Treat it as an
experiment, not as a deployment path.

## Known defects

The generated code compiles, and for the one model checked here it computes the wrong numbers.

Model: FP32 `ReLU(xW + b)` with `W = [[1,2,-3],[4,-5,6]]`, `b = [1,2,3]`: two inputs, three scores.
The generated library was compiled with a host C++ compiler and asked for the nine inputs from
`{-1,0,1}²`:

| | Result |
|---|---|
| JVM CPU backend | all 27 scores right |
| Generated C++ on the host | **15 of 27 scores wrong**, in 6 of the 9 inputs |

- The transpose of the weight matrix is emitted as a layer that reads the *input*. The generated
  function therefore reads 6 floats from an input that has 2, which is a read past the caller's
  array, and the second input never reaches the dense layer.
- The header reports an input length of 6 (it is 2) and 0 parameter bytes (there are 36).

`DenseReluHostRegressionTest` pins this. It fails when the exporter is repaired, and says what to
change then. One model on one host; nothing here has run on a board.

Because of this, **every export is refused by default**: `CCodegenFacade` throws
`UnverifiedExportException` unless the call passes `allowUnverified = true`. If you opt in, check
the numbers of the generated library against the JVM yourself.

## Quick start

Needs JDK 21 or newer and a host C++ compiler (`c++`, or set `CXX`) for the regression.

```sh
cd arduino
./gradlew check                 # 29 tests
./gradlew denseReluHostSample   # export, compile on the host, print expected and generated scores
```

Export from code:

```kotlin
val result = CCodegenFacade().exportToArduinoLibrary(
    model = model,
    forwardPass = { ctx -> module(ctx).forward(exampleInput(ctx), ctx) },
    outputPath = "build/generated/arduino",
    libraryName = "MyModel",
    allowUnverified = true,     // required: see "Known defects"
)
```

The design of the exporter is described in [docs/arduino-c-codegen.adoc](docs/arduino-c-codegen.adoc).

## Build

A standalone Gradle project. SKaiNET comes from Maven Central, pinned to the 0.68.0 BOM in
`gradle/libs.versions.toml`. Only the JVM target is built. The Android, Apple and Linux source
sets of the former module are kept in `src/` and are not compiled. Nothing is published from here.

The package is unchanged: `sk.ainet.compile.c`.

## License

MIT, see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
