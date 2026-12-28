"""Checks the native fq3 and fq4 kernels against FITQ's official end-to-end vectors, and against each other.

    ./build.sh && python3 test.py [--check build/check] [--runner 'qemu-aarch64 -L /usr/aarch64-linux-gnu']
"""
import argparse
import hashlib
import itertools
import json
import pathlib
import struct
import subprocess
import tempfile

import numpy as np

here = pathlib.Path(__file__).resolve().parent
vectors = here.parent / "src/test/resources/vectors_v2/e2e_256x512"
args = argparse.ArgumentParser()
args.add_argument("--check", default=str(here / "build/check"))
args.add_argument("--runner", default="", help="for example 'qemu-aarch64 -L /usr/aarch64-linux-gnu'")
args = args.parse_args()


def run(bits, streams, scales, sign_in, out_signs, x, rot_in, rot_out, block, unit):
    rows, cols, batch = len(scales), x.shape[1], len(x)
    with tempfile.TemporaryDirectory() as tmp:
        case, result = pathlib.Path(tmp, "case"), pathlib.Path(tmp, "result")
        case.write_bytes(struct.pack("<6ifi", rows, cols, rot_in, rot_out, block, batch, unit, bits)
                         + b"".join(p.tobytes() for p in (streams, scales, sign_in, out_signs, x)))
        names = subprocess.run([*args.runner.split(), args.check, case, result], check=True, capture_output=True, text=True).stdout.split()
        data = result.read_bytes()
    blocks = cols // block
    one = np.dtype([("q", "i1", cols), ("scale", "<f4", (blocks,)), ("sum", "<i4", (blocks,)),
                    ("dots", "<i4", (rows, blocks)), ("rotated", "<f4", rows), ("y", "<f4", rows)])
    size = one.itemsize * batch
    assert len(data) == size * len(names)
    return {n: data[i * size:(i + 1) * size] for i, n in enumerate(names)}, one


def close(want, got):
    """The format's own tolerance: 2^-22 of the largest value of the row."""
    return np.all(np.abs(want.astype("f8") - got) <= 2.0 ** -22 * np.abs(want).max(axis=1, keepdims=True))


# 1. Official vectors.
raw = (vectors / "model.safetensors").read_bytes()
size = struct.unpack("<Q", raw[:8])[0]
header = json.loads(raw[8:8 + size])
types = {"U32": "<u4", "F32": "<f4"}


def tensor(name):
    t = header[name]
    start, end = t["data_offsets"]
    return np.frombuffer(raw[8 + size + start:8 + size + end], types[t["dtype"]])


manifest = json.loads((vectors / "fitq_manifest.json").read_text())
meta = json.loads((vectors / "e2e_expected.json").read_text())
golden = np.load(vectors / "e2e_reference.npz")
for bits in (3, 4):
    code = f"fq{bits}"
    weight = manifest["tensors"][meta["codes"][code]["tensor"]]
    sign = manifest["tensors"][weight["sign_in"]]
    part = {k: tensor(v) for k, v in weight["parts"].items()}
    unit = struct.unpack(">f", bytes.fromhex(weight["unit"]))[0] if isinstance(weight["unit"], str) else weight["unit"]
    results, one = run(bits, part["streams"], part["s_row"], tensor(sign["parts"]["bits"]), part["out_signs"], golden["X"],
                       weight["rot_in"], weight["rot_out"], 128, unit)
    for name, data in results.items():
        r = np.frombuffer(data, one)
        assert np.array_equal(r["q"], golden["X_q"].reshape(r["q"].shape)), f"{code} {name}: INT8 activations"
        assert np.array_equal(r["sum"], golden["X_block_sum"].reshape(r["sum"].shape)), f"{code} {name}: block sums"
        # The kernel rotates in FP32 and the reference in FP64, so the scales may differ in the last bits.
        assert close(golden["X_scale"].reshape(r["scale"].shape), r["scale"]), f"{code} {name}: block scales"
        assert hashlib.sha256(r["dots"].tobytes()).hexdigest() == meta["codes"][code]["dot_u8_sha256"], f"{code} {name}: integer sums"
        for field, key in (("rotated", f"y_rot_a8__{code}"), ("y", f"y_a8__{code}")):
            want = golden[key].reshape(r[field].shape)
            error = (np.abs(want.astype("f8") - r[field]).max(axis=1) / np.abs(want).max(axis=1)).max()
            print(f"{code}, official vectors, {name:10} {field:8} error at most 2^{np.log2(max(error, 1e-30)):.1f} of the largest value")
            assert close(want, r[field]), f"{code} {name}: {field} is outside FITQ's tolerance"

# 2. Random weights in other shapes: every kernel gives the bits of the scalar one.
rng = np.random.default_rng(0)
digest = hashlib.sha256()
cases = [(16, 16, 16, 1, 16), (48, 80, 16, 16, 16), (272, 512, 128, 16, 128), (1024, 2048, 128, 128, 128),
         (528, 768, 256, 1, 768), (2048, 6144, 128, 128, 128)]
for bits, (rows, cols, rot_in, rot_out, block) in itertools.product((3, 4), cases):
    x = rng.standard_normal((3, cols), "f4")
    x[1, :block] = 0
    x[2] *= 1e4
    results, one = run(bits, rng.integers(0, 2 ** 32, rows * cols // 32 * bits, "u4"), rng.random(rows, "f4"),
                       rng.integers(0, 2 ** 32, (cols + 31) // 32, "u4"), rng.integers(0, 2 ** 32, (rows + 31) // 32, "u4"),
                       x, rot_in, rot_out, block, 0.12)
    assert all(np.isfinite(np.frombuffer(d, one)["y"]).all() for d in results.values())
    assert len(set(results.values())) == 1, f"fq{bits} kernels differ for {rows} x {cols}"
    digest.update(results["scalar"])
print(f"{len(cases)} random shapes with fq3 and fq4: {', '.join(results)} agree bit for bit, digest {digest.hexdigest()[:16]}")
