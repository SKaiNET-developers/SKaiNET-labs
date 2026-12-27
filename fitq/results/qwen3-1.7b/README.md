# Qwen3-1.7B on DGX Spark · FITQ 2.0 and GGUF K-quants

For SKaiNET, the most promising first prototype is a **4-bit FITQ reader**. In this experiment its complete package was 13.30 MB smaller than Q4_K_M and it changed 136 of the original model’s high-confidence predictions, compared with 495 for Q4_K_M. Before investing in optimized kernels, compare against calibrated GGUF and measure native speed and peak memory on target devices.

[Three-page report](report.pdf) · [Detailed comparison](comparison.md) · [Evaluation JSON](data/) · [Provenance and hashes](data/provenance.json)

## What we measured

We used [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) as the BF16 reference. Each candidate saw the same 93,447 scored token positions across 72 standard and 12 long-context documents. The evaluator compared next-token distributions with the same preceding text at each position. Lower forward KL means closer predictions. Top-1 agreement counts identical first choices. Confident flips count changed first choices among 57,767 positions where the reference assigned at least 90% probability to its first choice.

| Recipe | Complete MB | Forward KL, nats/token ↓ | Top-1 ↑ | Confident flips ↓ | Perplexity increase ↓ |
|---|---:|---:|---:|---:|---:|
| FITQ W3A16 | 1,092.99 | 0.152779 | 88.99% | 855 | +13.56% |
| GGUF Q3_K_M | 1,073.24 | 0.429815 | 80.96% | 2,791 | +31.64% |
| FITQ W4A16 | 1,269.14 | 0.038034 | 94.36% | 136 | +3.74% |
| GGUF Q4_K_M | 1,282.44 | 0.106962 | 90.56% | 495 | +10.04% |

Complete MB counts the original FITQ conversion folder or the self-contained GGUF file, in decimal units. The [shard table](comparison.md) excludes FITQ side files. Core widths are nominal. The reference perplexity was 7.137 and smaller increases are better. Even with FITQ's advantage at each width, Q4_K_M had lower divergence than FITQ W3A16.

## How consistent was the difference?

Across all 84 documents at each width, FITQ had lower forward KL. For the pooled gap (GGUF minus FITQ), we resampled paired documents 2,000 times with replacement, using seed 0 and weighting by scored tokens within each resample.

| Pair | Gap in nats/token | Individual 95% percentile interval |
|---|---:|---:|
| Q3_K_M minus W3A16 | 0.277036 | 0.250210 to 0.306589 |
| Q4_K_M minus W4A16 | 0.068928 | 0.061180 to 0.078940 |

For each pair the two-sided signed-rank test gave W = 0 and p = 1.74e-15 (continuity-corrected normal approximation). The exact two-sided sign test gave p = 2.07e-25 after Bonferroni correction for two comparisons. These tests assume independent documents. Related texts could reduce the effective sample size. Only forward KL was tested here.

## Reproduce or audit

1. From this directory, run `python3 verify.py` with NumPy 2 and Python assertions enabled. Compare with [saved output](verification.txt). This checks report digests and repeats the paired analysis from per-document scores without a GPU. It does not recompute model logits or rehash remote model files.
2. To regenerate the checkpoints, follow the [FITQ instructions](../../EVALUATION.md) and then the [GGUF instructions](../../GGUF.md). Use the same checkout and Python environment for both steps. No checkpoint is included here.
3. The run used an NVIDIA GB10, PyTorch 2.14.1+cu130, [FITQ 2.0.2](https://github.com/Morrowmake/fitq/tree/d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8) and [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0). The Spark needed matching Python development headers for Triton.

## Scope

FITQ used its bundled calibration set. The llama.cpp recipes used no importance matrix. Both paths decoded weights into the same BF16 evaluator with 16-bit activations. FITQ-only A8 reports are supplementary. The comparison covers one checkpoint and one held-out corpus. Native throughput, memory use, free-running generation and task accuracy remain open questions.
