# Compare FITQ weights and activations on DGX Spark

Run from the `fitq` directory in Bash. This companion to Michal's script uses
its machine check only. It has no upload step.

1. Run `python3 evaluate.py check`. This creates the working directory and checks
   the GPU, tools and free disk space. It installs nothing. Allow additional room
   in the Hugging Face cache if it lives on another disk.
2. Run the short trial inside tmux. This installs dependencies in a dedicated
   environment and downloads the pinned Qwen3-1.7B snapshot. **It still converts
   the entire 3-bit model.** Only evaluation is shortened to eight documents
   of up to 2,048 tokens per activation mode.

   ```bash
   set -o pipefail
   python3 evaluate.py smoke 2>&1 | tee -a ~/fitq-smoke.log
   ```

3. Inspect the two reports and the paired comparison. If they look good, run
   `python3 evaluate.py full 2>&1 | tee -a ~/fitq-full.log` in the same shell.
   Full runs convert both widths independently of the trial and use FITQ's
   default held-out evaluation including long contexts.

## Reading the results

Look in the printed run directory under `~/skainet-fitq-eval/runs/<environment-id>/` (smoke or full).
Set `FITQ_DIR` to change the working directory before starting.
The default PyTorch index is cu130. Override with `TORCH_INDEX` if needed.

- `w3a16.json` and `w4a16.json` measure compressed core weights with 16-bit
  activations against the BF16 reference. The corresponding A8 reports add
  simulated 8-bit activations. These measure prediction quality, not serving speed.
- In `X-vs-Y.json`, X is the baseline. Compare A16 with A8 at fixed width,
  then 4-bit with 3-bit at fixed activation precision. Check KL divergence,
  token agreement and high-confidence flips alongside the paired intervals.
- `results.json` records commands, elapsed seconds, hashes and sizes.
  Storage bits per weight = 8 × total bytes of top-level safetensors files
  (including headers) / 1,720,574,976 unique source parameters. The pinned
  Qwen configuration ties the embedding and output weights. Folder bytes also
  include companion files. Use the same denominator for other formats.
- `environment.json` records the source revisions, hardware and installed
  versions. Dependencies are recorded after installation, not fully locked.

Repeat the same command after interruption. Completed conversions are verified
again, damaged evaluation reports are regenerated and comparisons are rebuilt.
An interruption during conversion depends on FITQ's own recovery support.
Changes to the recorded environment or script automatically select a separate result directory. If verified weights change, start with a fresh `FITQ_DIR`.
Keep the logs and environment metadata local until checked for machine paths.

Run offline workflow tests with `python3 -B -m unittest -v test_evaluate`.
They simulate FITQ commands and do not test hardware or model quality.
