# Third-party notices

This project is MIT-licensed (see `LICENSE`). It depends on or references the components below.

| Component | License | How it is used |
|---|---|---|
| [SKaiNET](https://github.com/SKaiNET-developers/SKaiNET) (`sk.ainet.core:*`) | MIT | Dependency, resolved from Maven Central |
| [libminerva](https://github.com/kavishka-dot/libminerva) | Stated as MIT in its README; the repository has no `LICENSE` file at the time of writing | **Referenced, not vendored.** The exporter calls the compiler script and builds against the runtime from a checkout you supply (`MINERVA_RUNTIME_ROOT`). No libminerva source is redistributed here |
| [NumPy](https://numpy.org) | BSD-3-Clause | Used by the libminerva compiler and by `scripts/run-real-runtime-profile.sh` to write calibration data; installed by you |

The host and firmware harness files this exporter generates are written by this project's own
code. They include libminerva headers by name and do not contain libminerva source.
