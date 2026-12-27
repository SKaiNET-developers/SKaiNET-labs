"""Qwen3-only decoded GGUF adapter for the pinned FITQ A16 evaluator."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from evaluate import PARAMS, digest, save

LINEARS = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.up_proj": "ffn_up",
    "mlp.gate_proj": "ffn_gate",
    "mlp.down_proj": "ffn_down",
}
NORMS = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
}


class Weights:
    """Supply decoded tensors to FITQ's existing layer replacement code."""

    def __init__(self, path, device="cpu", layers=28):
        import gguf

        self.device = device
        self.header = {}
        self._experts = {}
        self.reader = gguf.GGUFReader(str(path))
        fields = {t.name: t for t in self.reader.tensors}
        self.mapping = {
            "model.embed_tokens.weight": "token_embd.weight",
            "lm_head.weight": (
                "output.weight" if "output.weight" in fields else "token_embd.weight"
            ),
            "model.norm.weight": "output_norm.weight",
        }
        self.names_map = {
            (-1, "embed_tokens"): "model.embed_tokens.weight",
            (-1, "lm_head"): "lm_head.weight",
        }
        for i in range(layers):
            for name, key in {**LINEARS, **NORMS}.items():
                full = f"model.layers.{i}.{name}.weight"
                self.mapping[full] = f"blk.{i}.{key}.weight"
                if name in LINEARS:
                    self.names_map[i, name] = full
        diff = set(fields) ^ set(self.mapping.values())
        if diff:
            raise ValueError(
                f"Unexpected or missing Qwen3 GGUF weights: {sorted(diff)}"
            )
        self.fields = fields
        self.tensors = {
            k: {"kind": "exact" if "norm" in k else "gguf"} for k in self.mapping
        }
        self.used = set()

    def __enter__(self):
        return self

    def __exit__(self, typ, value, tb):
        missing = self.mapping.keys() - self.used
        if typ is None and missing:
            raise ValueError(f"Evaluator skipped weights: {sorted(missing)}")

    def linear_names(self):
        return self.names_map

    def entry(self, name):
        return self.tensors[name]

    def weight(self, name):
        import gguf
        import numpy as np
        import torch

        t = self.fields[self.mapping[name]]
        self.used.add(name)
        # Bound temporary unpacking arrays, particularly for vocabulary tables.
        raw = t.data
        shape = tuple(reversed(t.shape))
        out = np.empty(shape, dtype=np.float32)
        for start in range(0, len(raw), 1024):
            chunk = slice(start, start + 1024)
            values = gguf.dequantize(raw[chunk], t.tensor_type)
            if values.shape != out[chunk].shape:
                raise ValueError(f"Invalid decoded shape for {name}")
            out[chunk] = values
        return torch.from_numpy(out)


def validate_source(source, path):
    import torch
    from safetensors import safe_open

    weights = Weights(path)
    index = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for name in weights.mapping:
        key = (
            name
            if name in index
            else ("model.embed_tokens.weight" if name == "lm_head.weight" else name)
        )
        with safe_open(source / index[key], framework="pt", device="cpu") as f:
            original = f.get_tensor(key)
            if not torch.equal(original.float(), weights.weight(name)):
                raise ValueError(f"BF16 round-trip differs for {name}")
    print("All BF16 GGUF weights match the pinned checkpoint", flush=True)


def matched(base, candidate, rows):
    for report in (base, candidate):
        if (
            len(report["per_row"]) != rows
            or report["activation_route"] != "a16"
            or report["dtype"] != "bf16"
            or report.get("in_sample_warning")
            or not report["text"].get("trimmed_ids_sha256")
        ):
            raise ValueError("Incomplete or incompatible A16 report")
    for field in (
        "scored_tokens",
        "orig_model",
        "score_tokens_mode",
        "kl_mask_mode",
        "layers_evaluated",
        "total_valid_tokens",
    ):
        if base[field] != candidate[field]:
            raise ValueError(f"Mismatch in {field}")
    if base["text"]["trimmed_ids_sha256"] != candidate["text"]["trimmed_ids_sha256"]:
        raise ValueError("Evaluation token mismatch")


def score(source, path, reference, dest):
    import fitq.eval as ev
    from fitq.eval_compare import compare_eval_reports

    base = json.loads(reference.read_text())
    rows = 8 if reference.parent.name == "smoke" else 84
    opts = {"rows": 8, "seq_len": 2048} if rows == 8 else {}
    # Scope the input adapter to this one evaluation. No edits to FITQ on disk.
    with (
        patch.object(ev, "HxFile", Weights),
        patch.object(ev, "resolve_weights_path", Path),
    ):
        report = ev.evaluate_checkpoint(
            source,
            path,
            [ev.default_eval_source()],
            activation="a16",
            dtype="bf16",
            batch_size=1,
            **opts,
        )
    matched(base, report, rows)
    report["gguf"] = {
        "sha256": digest(path),
        "file_bytes": path.stat().st_size,
        "file_bpw": 8 * path.stat().st_size / PARAMS,
    }
    paired = compare_eval_reports(
        base, report, base_label=reference.stem, cand_label=path.stem
    )
    save(dest, report)
    save(dest.with_suffix(".paired.json"), paired)
    print(path.name, report["gguf"], report["metrics"])


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate_source(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == "score":
        score(*map(Path, sys.argv[2:]))
    else:
        raise SystemExit("Expected validate or score")
