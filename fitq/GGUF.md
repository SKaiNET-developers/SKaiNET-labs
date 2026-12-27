# Qwen3-1.7B · compare FITQ with GGUF

Run after a completed [FITQ experiment](EVALUATION.md) on the same Spark.
Use Bash, Git, Make, GCC, Python 3.12 with headers, the existing virtual
environment, the cached Hugging Face snapshot, and free GPU memory.
Reserve 32 GiB of available unified memory and about 15 GB of disk.
The standalone command leaves services alone.

```sh
bash compare-gguf.sh "$HOME/skainet-fitq-eval/runs/<environment-id>/full"
```

The script verifies the two reference reports against results.json, checks
the installed packages and FITQ commit, builds the CPU quantizer from
[llama.cpp b12977](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0),
and uses its gguf-py reader. New build tools and extra Python packages stay
in a separate working directory. No model is downloaded or uploaded.

1. Export the cached Qwen revision to BF16 GGUF. Decode every tensor and
   require exact equality with the source, including the output projection.
2. Quantize independently to Q3_K_M and Q4_K_M with llama-quantize defaults
   and 12 CPU threads, without an importance matrix. FITQ uses calibration.
   This compares two recipes, not just their file containers.
3. For each file, temporarily substitute a GGUF tensor reader inside the
   pinned FITQ evaluation process. Decode to floating point and use its
   BF16/A16 layer execution, reference tokenizer, held-out texts, masks,
   and metrics. The reader is specific to dense Qwen3 with 28 layers.
   A missing output matrix reuses the input embedding. Every expected
   weight must be consumed. No project or library source is patched on disk.
4. Require the same 84 documents, token digest, score modes and token counts.
   FITQ's paired comparator checks row identities, domains and token counts.
   The 3-bit pair uses W3A16 as baseline and the 4-bit pair uses W4A16.
   Read the actual byte sizes before interpreting nominally matched pairs.

The printed directory contains comparison.md, detailed JSON reports,
paired statistics, model hashes and the generated models. FITQ shard
bytes and GGUF file bytes have different packaging overhead. Count
tokenizer files separately for a deployment-size comparison. The A8
experiment simulates FITQ-specific activation quantization and is excluded.
Native throughput, runtime memory and task accuracy need separate tests.

For the synthetic CPU check, put llama-quantize on PATH, use the FITQ
environment with gguf-py importable, then run `python check_gguf.py`.
This generates tiny random weights, verifies a lossless BF16 control
and exercises both quantizers and the paired evaluator without a download.
