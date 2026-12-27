"""Run the Qwen3 FITQ experiment locally on a DGX Spark. See EVALUATION.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
FITQ = "d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8"
# Tied embedding, 28 blocks (attention, MLP, norms), final norm.
PARAMS = 151936*2048 + 28*(6144*2048 + 3*6144*2048 + 4096 + 256) + 2048


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def capture(*args):
    return subprocess.check_output(args, text=True).strip()


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, check=True)


def check_dependencies():
    check = subprocess.run(["python", "-m", "pip", "check"], text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(check.stdout, flush=True)
    if not check.returncode:
        return
    warning = "nvidia-cusparselt-cu13 0.8.1 is not supported on this platform"
    if (platform.machine() != "aarch64" or check.returncode != 1
            or check.stdout.strip() != warning):
        check.check_returncode()
    # Check the actual binary before tolerating this one wheel tag warning.
    run("python", "-c", """import ctypes
from importlib.metadata import distribution
dist = distribution("nvidia-cusparselt-cu13")
print(dist.read_text("WHEEL"))
libs = [f for f in dist.files if f.name.startswith("libcusparseLt.so")]
if not libs:
    raise RuntimeError("Missing cuSPARSELt library")
import torch
for f in libs:
    path = dist.locate_file(f)
    with path.open("rb") as stream:
        header = stream.read(20)
    if header[:6] != bytes([127,69,76,70,2,1]) or int.from_bytes(header[18:20], "little") != 183:
        raise RuntimeError(f"Expected an ARM64 ELF library: {path}")
    lib = ctypes.CDLL(str(path))
    getattr(lib, "cusparseLtInit")
    print("Verified ARM64 library and loaded cuSPARSELt:", path)""")


def setup(base):
    src = base / "fitq"
    env = base / "venv"
    if not src.exists():
        run("git", "clone", "https://github.com/Morrowmake/fitq.git", src)
    if capture("git", "-C", src, "status", "--porcelain"):
        raise SystemExit("FITQ checkout has local edits. Use a fresh FITQ_DIR.")
    run("git", "-C", src, "checkout", "--detach", FITQ)
    if not (env / "bin/python").exists():
        run("python3", "-m", "venv", env)
    os.environ["PATH"] = str(env / "bin") + os.pathsep + os.environ["PATH"]
    if not (env / "bin/fitq").exists():
        run("python", "-m", "pip", "install", "--upgrade", "pip")
    index = os.getenv("TORCH_INDEX", "https://download.pytorch.org/whl/cu130")
    run("python", "-m", "pip", "install", "torch", "--index-url", index)
    run("python", "-m", "pip", "install", "-e", str(src) + "[cuda]")
    check_dependencies()
    run("python", "-c", """import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
x = torch.ones((128,128), device='cuda', dtype=torch.bfloat16)
if not (x @ x == 128).all().item():
    raise RuntimeError("CUDA BF16 multiplication failed")
print("CUDA BF16 multiplication passed")""")
    run("fitq", "probe")
    return {
        "model": MODEL, "revision": REV, "fitq": FITQ,
        "script": digest(Path(__file__)), "platform": platform.platform(),
        "torch_index": index, "python": capture("python", "-V"),
        "packages": capture("python", "-m", "pip", "freeze").splitlines(),
        "cuda": capture("nvcc", "--version"),
        "gpu": capture("nvidia-smi", "--query-gpu=name,driver_version",
                       "--format=csv,noheader"),
    }


def experiment(root, model, smoke):
    state = root / "results.json"
    results = json.loads(state.read_text()) if state.exists() else {}
    extra = ["--rows", "8", "--seq-len", "2048"] if smoke else []

    def step(key, args, report=None):
        if key in results:
            if report is None or (report.is_file() and
                                  digest(report) == results[key]["sha256"]):
                return
        start = time.monotonic()
        entry = {"command": list(map(str, args))}
        if report is not None:
            tmp = report.with_suffix(".partial.json")
            tmp.unlink(missing_ok=True)
            run(*args, "--out", tmp)
            data = json.loads(tmp.read_text())
            if not isinstance(data, dict) or not data:
                raise ValueError(f"Empty or invalid report: {tmp}")
            tmp.replace(report)
            entry["sha256"] = digest(report)
        else:
            run(*args)
        entry["seconds"] = round(time.monotonic() - start, 3)
        results[key] = entry
        save(state, results)

    for width in ([3] if smoke else [3, 4]):
        key = f"w{width}"
        out = root / key
        role = ["--role-widths", f"core={width}"]
        run("fitq", "plan", model, *role)
        step(key, ["fitq", "convert", model, out, *role, "-y"])
        run("fitq", "verify", out)
        files = sorted(out.glob("*.safetensors"))
        if not files:
            raise ValueError(f"No weights in {out}")
        hashes = {p.name: digest(p) for p in files + [out / "fitq_manifest.json"]}
        if results[key].get("hashes", hashes) != hashes:
            raise ValueError("Checkpoint changed. Use a fresh run directory.")
        size = sum(p.stat().st_size for p in files)
        results[key].update(hashes=hashes, weight_bytes=size, parameters=PARAMS,
                            storage_bpw=8*size/PARAMS,
                            folder_bytes=sum(p.stat().st_size for p in out.rglob("*")
                                             if p.is_file()))
        save(state, results)
        for act in ("a16", "a8"):
            name = key + act
            step(name, ["fitq", "eval", model, out, "--dtype", "bf16",
                        "--activation", act, *extra], root / f"{name}.json")

    pairs = [("w3a16", "w3a8")]
    if not smoke:
        pairs += [("w4a16", "w4a8"), ("w4a16", "w3a16"), ("w4a8", "w3a8")]
    for a, b in pairs:
        # Recompute comparisons whenever their input reports may have changed.
        name = f"{a}-vs-{b}"
        results.pop(name, None)
        step(name, ["fitq", "eval-compare", root / f"{a}.json", root / f"{b}.json"],
             root / f"{name}.json")
    print("Results:", root)


def result_directory(base, mode, metadata):
    """Reuse only results from the same recorded environment."""
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:20]
    root = base / "runs" / key / mode
    record = root / "environment.json"
    if root.exists():
        if not record.is_file() or json.loads(record.read_text()) != metadata:
            raise SystemExit(f"Missing or conflicting environment record in {root}")
    else:
        root.mkdir(parents=True)
        save(record, metadata)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "smoke", "full"])
    args = parser.parse_args()
    base = Path(os.getenv("FITQ_DIR", "~/skainet-fitq-eval")).expanduser().resolve()
    os.environ["SKAINET_DIR"] = str(base)
    os.environ["PATH"] += os.pathsep + "/usr/local/cuda/bin"
    run("bash", HERE / "spark-fitq.sh", "check")
    import sysconfig
    include = sysconfig.get_path("include")
    probe = subprocess.run(["gcc", "-I", include, "-x", "c", "-fsyntax-only", "-"],
                           input="#include <Python.h>\n", text=True)
    if probe.returncode:
        raise SystemExit(f"Cannot compile with {include}/Python.h. "
                         "Install matching Python development headers "
                         "(python3.12-dev on Ubuntu with Python 3.12).")
    if args.mode == "check":
        return
    import fcntl
    with (base / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = setup(base)
        root = result_directory(base, args.mode, metadata)
        print("Run directory:", root, flush=True)
        model = capture("python", "-c",
                        "from huggingface_hub import snapshot_download; "
                        f"print(snapshot_download({MODEL!r}, revision={REV!r}))")
        experiment(root, model, args.mode == "smoke")


if __name__ == "__main__":
    main()
