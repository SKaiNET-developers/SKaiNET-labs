# Q4_K on ARM: is the new kernel 15% faster?

Decides whether [SKaiNET #1840](https://github.com/SKaiNET-developers/SKaiNET/pull/1840) is merged.
It is accepted when **one thread is at least 1.15 times as fast** on an Apple M chip **and** on the DGX Spark, with bit-identical results.

| Machine | Result |
| --- | --- |
| Apple M chip | Apple M1 Pro median 1.695 PASS, same bits |
| DGX Spark | DGX Spark median 1.590 PASS, same bits |
| Arduino VENTUNO Q, Cortex-A78C | 1.7 (GCC 8.3), 1.9 (Clang 19) |
| Arduino VENTUNO Q, Cortex-A55 | 1.5 (GCC 8.3), 1.3 (Clang 19) |
| Synaptics SL2619, Cortex-A55 | 1.5 (GCC 8.3), 1.3 (Clang 19) |

The boards were timed with the same `time.c` and kernels, built by hand. They do not count for the decision.

## Run it

About 1 minute after cloning. Needs an ARM64 CPU with dot-product instructions, Bash, Git and a C11 compiler. No model, no root, no Gradle.
Close other programs first. On a Mac use mains power, low power mode off.

```bash
mkdir q4k-arm-task && cd q4k-arm-task
git clone -b feature/q4k-arm-timing https://github.com/SKaiNET-developers/SKaiNET-labs.git labs
git clone -b feature/q4k-arm-sums https://github.com/SKaiNET-developers/SKaiNET.git core-new
git -C core-new checkout --detach 4439fbd574a2e6d09cb7e9eeacc9e543b7b974d0
git -C core-new worktree add --detach ../core-old 9c4f196aeb69ee4ac87909a37f6b30ab1f62493e
labs/q4k-arm/run.sh core-old core-new m1-pro      # on the Spark: spark
```

| Checkout | Commit | What |
| --- | --- | --- |
| `core-old` | `9c4f196a` | `develop` just before the change |
| `core-new` | `4439fbd5` | branch `feature/q4k-arm-sums`, pull request #1840 |

The last line is the result:

    RESULT m1-pro: PASS, median factor 1.xxx on the large matrix (needed: 1.15), same bits: yes

- `INVALID` is not a result; the reason is in the line. Differing bits mean the change is wrong: report it.
- If the three factors of the `4096 x 8192` lines differ by more than 0.05, or the median is between 1.10 and 1.20, run twice more with new labels
  (`m1-pro-2`, `m1-pro-3`) and use the median of the three RESULT factors.
- On Linux the script pins itself to a core of the fastest kind. On the Spark that must be a Cortex-X925: check with `lscpu -e=CPU,MAXMHZ,MODELNAME`,
  and choose another with `CORE=<number>` in front of the command. macOS chooses the core itself.

## Hand in

`run.sh` writes `results/<label>.txt`, without host or user names. Send all logs, including bad ones, as a pull request that also fills in the table above.
Change neither kernels nor flags.

## Then

| Outcome | #1840 |
| --- | --- |
| Both reach 1.15 | mark ready and merge |
| Only one does | the maintainer decides |
| Neither does | close |

This measures the kernel only, not tokens per second.
