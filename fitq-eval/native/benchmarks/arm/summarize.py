"""Summarize the paired median timings printed by run.sh."""
import sys
from pathlib import Path
from statistics import median


def summary(values):
    return f"{median(values):.1f} [{min(values):.1f}, {max(values):.1f}]"


def report(path):
    lines = path.read_text().splitlines()
    if "6 random shapes: scalar, neon agree bit for bit, digest ab203663be260416" not in lines:
        raise ValueError(f"{path}: missing expected scalar/NEON check")
    starts = [i for i, line in enumerate(lines) if line.startswith(("Run ", "Sensitivity:"))]
    expected = [f"Run {r} threads {t}" for r in range(1, 6)
                for t in ((1, 4) if r % 2 else (4, 1))]
    expected += [f"Sensitivity: threads {t}, 21 rounds" for t in (1, 4)]
    if [lines[i] for i in starts] != expected:
        raise ValueError(f"{path}: incomplete or unexpected run order")
    pairs = {1: [], 4: []}
    for i in starts:
        rows = lines[i+2:i+4]
        if len(rows) != 2 or not rows[0].strip().startswith("fq4 neon ") or not rows[1].strip().startswith("Q4_K (SKaiNET) "):
            raise ValueError(f"{path}: missing timing pair after {lines[i]}")
        f, q = (float(row.split()[2]) for row in rows)
        if not all(0 < x < float("inf") for x in (f, q)):
            raise ValueError(f"{path}: invalid timing")
        if lines[i].startswith("Run "):
            pairs[int(lines[i][-1])].append((f, q, 100 * q / f))
        else:
            t = int(lines[i].split()[2].rstrip(","))
            stats = " | ".join(summary(col) for col in zip(*pairs[t]))
            print(f"| {path.stem} | {t} | {stats} | {f} / {q} / {rows[0].split()[-1]} |")


for filename in sys.argv[1:] or ["m1-pro.txt", "spark.txt"]:
    report(Path(filename))
