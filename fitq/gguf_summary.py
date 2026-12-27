"""Generate comparable headline numbers from the paired A16 reports."""

import json
import sys
from pathlib import Path

from evaluate import PARAMS
from gguf_eval import matched


def summary(ref, work):
    def read(path):
        return json.loads(path.read_text())

    sizes = read(ref / "results.json")
    baseline = read(ref / "w3a16.json")
    lines = [
        "# Qwen3-1.7B · decoded weights · BF16 execution",
        "",
        (
            f"{baseline['scored_tokens']:,} scored tokens across 84 documents. "
            "FITQ sizes count weight shards. GGUF includes its embedded tokenizer and metadata."
        ),
        "",
        "| Candidate | MB | Bits / unique parameter | Forward KL | Top-1 | Top-5 | HC flips | PPL | PPL increase |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bits in (3, 4):
        for fmt in ("FITQ", "GGUF"):
            if fmt == "FITQ":
                name = f"w{bits}a16"
                report = read(ref / f"{name}.json")
                size = sizes[f"w{bits}"]["weight_bytes"]
            else:
                name = f"Q{bits}_K_M"
                report = read(work / f"{name}.json")
                size = report["gguf"]["file_bytes"]
            matched(baseline, report, 84)
            m = report["metrics"]
            lines.append(
                f"| {fmt} {name} | {size / 1e6:.2f} | {8 * size / PARAMS:.3f} | "
                f"{m['kl_mean']:.6f} | {m['top1_match']:.2%} | {m['top5_match']:.2%} | "
                f"{m['hc_flip_rate']:.2%} | {m['ppl_quant']:.3f} | {m['rel_delta_ppl_pct']:+.2f}% |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(*map(Path, sys.argv[1:])))
