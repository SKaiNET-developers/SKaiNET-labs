"""Recompute the two primary contrasts. Run with Python 3 and NumPy 2."""

import hashlib
import json
import math
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / "data" / (name + ".json")).read_text())


def verify():
    manifest = read("provenance")
    for name, value in manifest["report_sha256"].items():
        assert hashlib.sha256((root / "data" / name).read_bytes()).hexdigest() == value
    first = read("w3a16")
    for width in (3, 4):
        f, g, paired = map(
            read, [f"w{width}a16", f"Q{width}_K_M", f"Q{width}_K_M.paired"]
        )
        assert g["gguf"]["sha256"] == manifest["gguf_hashes"][f"Q{width}_K_M.gguf"]
        vectors = []
        for r in (f, g):
            for key in [
                "orig_model",
                "score_tokens_mode",
                "kl_mask_mode",
                "kl_mask_summary",
                "scored_tokens",
                "total_valid_tokens",
                "activation_route",
                "dtype",
                "layers_evaluated",
            ]:
                assert r[key] == first[key], key
            assert (
                not r["in_sample_warning"]
                and r["activation_route"] == "a16"
                and r["dtype"] == "bf16"
            )
            assert r["metrics"]["ppl_orig"] == first["metrics"]["ppl_orig"]
            assert (
                r["text"]["trimmed_ids_sha256"]
                == first["text"]["trimmed_ids_sha256"]
                == paired["trimmed_ids_sha256"]
            )
            rows = sorted(r["per_row"], key=lambda x: x["row"])
            assert [x["row"] for x in rows] == list(range(84))
            assert all(
                all(
                    x.get(k) == y.get(k)
                    for k in ("row", "tokens", "domain", "sub_domain", "seq_len")
                )
                for x, y in zip(rows, sorted(first["per_row"], key=lambda x: x["row"]))
            )
            tokens = np.array([x["tokens"] for x in rows])
            assert tokens.sum() == r["scored_tokens"] == 93447
            kl = np.array([x["kl_mean"] for x in rows])
            assert math.isclose(
                np.average(kl, weights=tokens), r["metrics"]["kl_mean"], abs_tol=1e-10
            )
            vectors.append(kl)
        a, b = vectors
        delta = b - a
        n = len(delta)
        assert np.all(delta > 0) and paired["docs"]["regressed"] == n
        # All positive, so negative rank sum = 0. No ties in absolute ranks.
        assert len(set(delta)) == n and paired["wilcoxon"]["statistic"] == 0
        z = (n * (n + 1) / 4 - 0.5) / math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        p = math.erfc(z / math.sqrt(2))
        assert math.isclose(p, paired["wilcoxon"]["p_value"], rel_tol=1e-8)
        # Exact two-sided sign test for unanimous wins, Bonferroni for two widths.
        sign = 2 / 2**n
        idx = np.random.default_rng(paired["bootstrap_seed"]).integers(
            n, size=(paired["bootstrap_resamples"], n)
        )
        diff = np.average(delta[idx], weights=tokens[idx], axis=1)
        ci = np.quantile(diff, [0.025, 0.975])
        gap = np.average(delta, weights=tokens)
        assert np.allclose(ci, paired["pooled"]["delta_ci95"], atol=1e-10, rtol=0)
        assert math.isclose(gap, paired["pooled"]["delta"])
        print(
            width,
            "bit | GGUF minus FITQ",
            gap,
            "CI",
            ci,
            "Wilcoxon",
            p,
            "sign",
            sign,
            "adjusted sign",
            2 * sign,
        )
        for domain in f["by_domain"]:
            print(
                domain, *(round(r["by_domain"][domain]["kl_mean"], 5) for r in [f, g])
            )


if __name__ == "__main__":
    verify()
