# Weight compression evaluation

Which compressed weight format is worth supporting in SKaiNET at around 3 bits per weight? This
project compares candidates with GGUF, which SKaiNET already reads, before any change to SKaiNET
itself.

**Status:** no results yet. The FITQ script is written, but has not been run on a Spark.

**Owner:** [mocarancan](https://github.com/mocarancan)

## What is compared

| Format | Bits per weight | State |
|---|---|---|
| GGUF Q3_K_M and Q4_K_M | about 4 and 5 | baseline, not measured yet |
| [FITQ 2.0](https://github.com/Morrowmake/fitq) | 3 and 4 | script ready |
| [EXL3](https://github.com/turboderp-org/exllamav3) | 3 and 4 | planned |

The test model is [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). Every format is scored
against the original full-precision model, on the same text.

## Run the FITQ part on a DGX Spark

You need about 120 GB of free disk space. The script uses no sudo and writes only to
`~/skainet-fitq` and the usual cache folders.

    bash spark-fitq.sh check     # look at the machine, install nothing
    tmux new -s fitq             # keeps running if the connection drops
    bash spark-fitq.sh           # install, convert, verify, evaluate

If it stops, run the same command again. Finished parts are skipped. The full log is
`~/skainet-fitq/log.txt`.

## Upload the results

You need write access to the SKaiNET-developers organization on Hugging Face. Log in once; the
script never asks for your token.

    source ~/skainet-fitq/venv/bin/activate
    hf auth login
    bash spark-fitq.sh upload

This lists what it will upload, asks for confirmation, and creates private repositories. Make them
public on Hugging Face once the results have been checked.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SKAINET_DIR` | `~/skainet-fitq` | working folder |
| `WIDTHS` | `3 4` | bits per weight to convert |
| `HF_ORG` | `SKaiNET-developers` | where to upload |
| `TORCH_INDEX` | PyTorch `cu130` | PyTorch build to install |

FITQ is pinned to version 2.0.2 (commit `d39814e`).

## Licence

MIT, see [LICENSE](../LICENSE). FITQ is a separate Apache-2.0 project; the script downloads it and
nothing from it is copied here.
