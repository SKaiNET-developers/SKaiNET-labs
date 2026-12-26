# FITQ 2.0 evaluation

[![SKaiNET incubator project](https://img.shields.io/badge/SKaiNET-incubator-orange)](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html#_project_status)

Is [FITQ 2.0](https://github.com/Morrowmake/fitq) worth supporting on SKaiNET's CPU path? This project
answers that before SKaiNET Core changes. FITQ stores one weight as several tensors (trellis-coded
streams, row scales, signs), which a SKaiNET `TensorView` cannot express today.

**Owner:** to be named (an open question of the PRD; an incubator project needs one).

## Status

| Question | Pass | Result |
|---|---|---|
| Is decoding correct? | All official FITQ vectors match | **Yes**, see below |
| Is it fast enough? | Native `fq4` reaches 50% of native Q4_K decode speed | Not measured: there is no `fq4` kernel yet |
| Does it save memory? | No more than Q4_K, no full FP32 copy | Not measured |
| Are the answers as good? | No larger output error, no lower token agreement than Q4_K | Not measured |

Nothing here says that FITQ is fast in SKaiNET. The decoder is scalar, reads whole tensors into the heap
and is the reference that the native kernel will be tested against.

## What the decoder is checked against

```
./gradlew test
```

This needs JDK 21 or later and nothing else: the vectors are in the repository. The results do not
depend on the hardware.

- **Official vectors** (`vectors_v2` at FITQ commit `ee2a20dc32`), the single-shard and the sharded
  checkpoint: all six storage kinds and all 15 codes. The decoded values have the published SHA-256, in
  the stored basis and in the model's own basis, so they are equal bit for bit.
- **Official end-to-end vectors**, 256 x 512 with 128-wide rotations, all 15 codes: INT8 activations,
  block scales, block sums and integer dot products are equal; the signed form (`q - 128`) as well. The
  FP32 outputs are within FITQ's own tolerance, 2^-22 of the largest value.
- **Every ring length each code allows**, against FITQ's independent reader. The official vectors have
  six of the short ones. `scripts/ring-vectors.py` generates the file.
- **Refusals:** version 1, other snapshots, unknown required features, FITQ 1.0 codes, partial and
  trimmed checkpoints, a changed manifest, and a single flipped bit in a weight.
- **The stored `unit` is used**, checked with a weight whose `unit` is not the default of its code.

`U32` tensors reach the decoder unchanged through the SafeTensors reader of SKaiNET 1.0.0-beta01.

## What is not here

- An `fq4` kernel, a SKaiNET `TensorView` over the weights and any speed or memory number.
- Unrotated weights in the INT8 forward pass. The specification calls their arithmetic A16 and does not
  define it. They decode correctly.
- The check of a shard's own SHA-256, which covers padding too. Each tensor's SHA-256 is checked on read.
- FITQ 1.0, drafter models, and reading a folder through `config.json`.

## Layout

| File | Contents |
|---|---|
| `FitqCode.kt` | The 15 codes and their constants |
| `RingDecoder.kt` | Trellis ring to code values |
| `Hadamard.kt` | Rotation and sign vectors |
| `FitqManifest.kt` | Manifest parsing, digests and refusals |
| `FitqCheckpoint.kt` | A folder, through SKaiNET's `StreamingSafeTensorsReader` |
| `ActivationReference.kt` | The specified INT8 forward pass, as a reference for kernels |

## License

MIT, see [LICENSE](LICENSE). Parts are derived from FITQ (Apache-2.0) and the test vectors are CC BY 4.0:
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
