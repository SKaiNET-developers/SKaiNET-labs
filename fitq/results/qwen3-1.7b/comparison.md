# Qwen3-1.7B · decoded weights · BF16 execution

93,447 scored tokens across 84 documents. FITQ sizes count weight shards. GGUF includes its embedded tokenizer and metadata.

| Candidate | MB | Bits / unique parameter | Forward KL | Top-1 | Top-5 | HC flips | PPL | PPL increase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FITQ w3a16 | 1076.69 | 5.006 | 0.152779 | 88.99% | 99.14% | 1.48% | 8.105 | +13.56% |
| GGUF Q3_K_M | 1073.24 | 4.990 | 0.429815 | 80.96% | 96.54% | 4.83% | 9.395 | +31.64% |
| FITQ w4a16 | 1252.85 | 5.825 | 0.038034 | 94.36% | 99.91% | 0.24% | 7.404 | +3.74% |
| GGUF Q4_K_M | 1282.44 | 5.963 | 0.106962 | 90.56% | 99.55% | 0.86% | 7.854 | +10.04% |
