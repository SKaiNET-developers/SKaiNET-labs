#!/usr/bin/env bash
# Run on Spark AFTER the FITQ run, with sufficient free memory. No service changes.
set -euo pipefail
cd "$(dirname "$0")"
base=${FITQ_DIR:-$HOME/skainet-fitq-eval}
ref=${1:?Supply the path to the completed FITQ full directory}
ref=$(realpath "$ref")
[[ $(basename "$ref") == full ]]
# When invoked by the Mac launcher, descriptor 7 already holds this lock.
if [[ ! /proc/$$/fd/7 -ef "$HOME/.skainet-fitq-session.lock" ]]; then
    exec 7>"$HOME/.skainet-fitq-session.lock"
fi
flock -n 7 || { echo "Spark experiment already running"; exit 1; }
exec 8>"$base/.lock"
flock -n 8 || { echo "FITQ environment in use"; exit 1; }
awk '/^MemAvailable:/ {ok=($2 >= 32*1024*1024)} END {exit !ok}' /proc/meminfo ||
    { echo "Reserve at least 32 GiB available memory before starting"; exit 1; }
source "$base/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
pin=1579b02545274244eb159d204218d8dfab37baf0
model=$(python - "$ref" "$base" <<'PY'
import json, sys
from pathlib import Path
from evaluate import MODEL, REV, FITQ, capture, digest
from huggingface_hub import snapshot_download
ref, base = map(Path, sys.argv[1:])
meta = json.loads((ref / "environment.json").read_text())
if (meta["model"], meta["revision"], meta["fitq"]) != (MODEL, REV, FITQ):
    raise SystemExit("Wrong source or FITQ version")
if capture("git", "-C", base/"fitq", "rev-parse", "HEAD") != FITQ or capture("git", "-C", base/"fitq", "diff", "HEAD", "--name-only"):
    raise SystemExit("FITQ checkout changed")
if capture("python", "-m", "pip", "freeze").splitlines() != meta["packages"]:
    raise SystemExit("FITQ dependencies changed")
results = json.loads((ref/"results.json").read_text())
for name in ("w3a16", "w4a16"):
    if digest(ref/(name+".json")) != results[name]["sha256"]:
        raise SystemExit("FITQ report changed")
print(snapshot_download(MODEL, revision=REV, local_files_only=True))
PY
)
work=$(mktemp -d "$base/gguf.XXXXXXXX")
echo "Comparison directory: $work"
exec > >(tee -a "$work/run.log") 2>&1
src=$work/llama.cpp
git init -q "$src"
git -C "$src" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$pin"
git -C "$src" checkout --detach FETCH_HEAD
[[ $(git -C "$src" rev-parse HEAD) == "$pin" ]]
# Keep all build and converter dependencies outside the FITQ environment.
python -m venv "$work/build-env"
build=$work/build-env/bin
"$build/pip" install 'cmake>=3.28,<4'
"$build/cmake" -S "$src" -B "$work/build" -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
"$build/cmake" --build "$work/build" --target llama-quantize -j 6
python -m pip install --target "$work/extras" --no-deps sentencepiece 'protobuf>=4.21,<5' requests charset-normalizer urllib3 idna certifi
export PYTHONPATH="$src/gguf-py:$work/extras"
export HF_HUB_OFFLINE=1
cp "$ref/environment.json" "$work/"
git -C "$src" rev-parse HEAD > "$work/llama-commit.txt"
python -m pip freeze --path "$work/extras" > "$work/extras.txt"
bf="$work/qwen-bf16.gguf"
python "$src/convert_hf_to_gguf.py" "$model" --outfile "$bf" --outtype bf16
python gguf_eval.py validate "$model" "$bf"
for bits in 3 4; do
    name="Q${bits}_K_M"
    gg="$work/$name.gguf"
    "$work/build/bin/llama-quantize" "$bf" "$gg" "$name" 12
    python gguf_eval.py score "$model" "$gg" "$ref/w${bits}a16.json" "$work/$name.json"
done
sha256sum "$work"/*.gguf > "$work/SHA256SUMS"
python gguf_summary.py "$ref" "$work" | tee "$work/comparison.md"
