#!/usr/bin/env bash
# Convert a small model to FITQ on an NVIDIA DGX Spark and measure its quality.
#
#   bash spark-fitq.sh          check, install, convert and evaluate
#   bash spark-fitq.sh check    check the machine only, install nothing
#   bash spark-fitq.sh upload   upload the results to Hugging Face
#
# Everything goes into one folder (~/skainet-fitq) and the Hugging Face cache.
# No sudo. If it stops, run it again: finished parts are skipped.
set -euo pipefail

BASE="${SKAINET_DIR:-$HOME/skainet-fitq}"
MODEL="Qwen/Qwen3-1.7B"
NAME="Qwen3-1.7B"
WIDTHS="${WIDTHS:-3 4}"
HF_ORG="${HF_ORG:-SKaiNET-developers}"
FITQ_COMMIT="d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8"   # FITQ 2.0.2
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
NEED_GB="${NEED_GB:-120}"

say()  { printf '\n==> %s\n' "$*"; }
fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

check() {
  say "Checking the machine"
  command -v nvidia-smi >/dev/null || fail "nvidia-smi not found. Is this the Spark?"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || fail "The GPU does not respond."
  command -v git >/dev/null || fail "git is missing."
  command -v g++ >/dev/null || fail "g++ is missing (package build-essential)."
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || fail "Python 3.10 or newer is required."
  python3 -c 'import ensurepip' 2>/dev/null || fail "The package python3-venv is missing."
  if ! command -v nvcc >/dev/null; then
    if [ -x /usr/local/cuda/bin/nvcc ]; then export PATH="/usr/local/cuda/bin:$PATH"
    else fail "The CUDA toolkit (nvcc) is missing."; fi
  fi
  mkdir -p "$BASE"
  local free; free=$(df -Pk "$BASE" | awk 'NR==2 {print int($4/1000000)}')
  echo "Free disk space: ${free} GB (at least ${NEED_GB} GB needed)"
  [ "$free" -ge "$NEED_GB" ] || fail "Not enough disk space. Use another disk: SKAINET_DIR=/path bash spark-fitq.sh"
  echo "All checks passed."
}

install() {
  say "Installing into $BASE"
  [ -d "$BASE/fitq/.git" ] || git clone https://github.com/Morrowmake/fitq.git "$BASE/fitq"
  git -C "$BASE/fitq" cat-file -e "$FITQ_COMMIT^{commit}" 2>/dev/null || git -C "$BASE/fitq" fetch origin
  git -C "$BASE/fitq" checkout -q "$FITQ_COMMIT"
  [ -x "$BASE/venv/bin/python" ] || python3 -m venv "$BASE/venv"
  # shellcheck disable=SC1091
  source "$BASE/venv/bin/activate"
  if [ ! -f "$BASE/.installed-$FITQ_COMMIT" ]; then
    python -m pip install --upgrade pip
    python -m pip install torch --index-url "$TORCH_INDEX"
    python -m pip install -e "$BASE/fitq[cuda]" huggingface_hub
  fi
  python - <<'PY' || fail "PyTorch cannot see the GPU. Stopping here; please share log.txt."
import sys, torch
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
sys.exit(0 if torch.cuda.is_available() else 1)
PY
  touch "$BASE/.installed-$FITQ_COMMIT"
  fitq probe | tee "$BASE/probe.txt"
}

convert() {
  local w out
  for w in $WIDTHS; do
    out="$BASE/$NAME-FITQ-${w}bit"
    if [ -f "$out.done" ]; then say "$w-bit: already done, skipping"; continue; fi
    say "$w-bit: plan"
    fitq plan "$MODEL" --role-widths "core=$w" | tee "$BASE/plan-${w}bit.txt"
    if [ ! -f "$out.converted" ]; then
      say "$w-bit: converting (the longest step)"
      fitq convert "$MODEL" "$out" --role-widths "core=$w" -y
      touch "$out.converted"
    fi
    say "$w-bit: verifying the files"
    fitq verify "$out"
    say "$w-bit: measuring quality"
    fitq eval "$MODEL" "$out" --out "$BASE/eval-${w}bit.json"
    touch "$out.done"
  done
  say "DONE. Results are in $BASE"
  echo "Next step: bash $0 upload"
}

upload() {
  [ -x "$BASE/venv/bin/python" ] || fail "Run the script without arguments first."
  # shellcheck disable=SC1091
  source "$BASE/venv/bin/activate"
  local w ready=""
  for w in $WIDTHS; do
    if [ -f "$BASE/$NAME-FITQ-${w}bit.done" ]; then ready="$ready $w"; fi
  done
  [ -n "$ready" ] || fail "No finished version yet."
  python -c 'import huggingface_hub as h; h.whoami()' >/dev/null 2>&1 \
    || fail "You are not logged in. Run: source $BASE/venv/bin/activate && hf auth login"
  say "About to upload to private repositories in $HF_ORG:"
  for w in $ready; do echo "    $HF_ORG/$NAME-FITQ-${w}bit"; done
  local answer=""
  read -r -p "Continue? [y/N] " answer || true
  case "$answer" in y|Y|yes|a|ano) ;; *) echo "Nothing was uploaded."; return 0 ;; esac
  for w in $ready; do
    python - "$HF_ORG/$NAME-FITQ-${w}bit" "$BASE/$NAME-FITQ-${w}bit" "$BASE/eval-${w}bit.json" <<'PY'
import sys
from huggingface_hub import HfApi
repo, folder, report = sys.argv[1:4]
api = HfApi()
api.create_repo(repo, private=True, exist_ok=True)
if not api.repo_info(repo).private:
    sys.exit(f"ERROR: {repo} already exists and is public. Stopping.")
api.upload_folder(repo_id=repo, folder_path=folder)
api.upload_file(repo_id=repo, path_or_fileobj=report, path_in_repo="skainet-eval.json")
print("Uploaded: https://huggingface.co/" + repo)
PY
  done
}

main() {
  case "${1:-run}" in
    check)  check ;;
    upload) upload ;;
    run)
      mkdir -p "$BASE"
      echo "Log: $BASE/log.txt"
      { check; install; convert; } 2>&1 | tee -a "$BASE/log.txt" ;;
    *) fail "Unknown command: $1 (use check, upload or nothing)" ;;
  esac
}
main "$@"
