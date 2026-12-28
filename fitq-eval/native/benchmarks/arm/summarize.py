"""Summarize the paired median timings printed by run.sh."""
import sys
from pathlib import Path
from statistics import median


def summary(values):
    return f"{median(values):.1f} [{min(values):.1f}, {max(values):.1f}]"


def report(path):
    lines = path.read_text().splitlines()
    if "6 random shapes with fq3 and fq4: scalar, neon agree bit for bit, digest 2ef2aa32136f35b7" in lines:
        kernels = ["fq3", "fq4"]
    elif "6 random shapes: scalar, neon agree bit for bit, digest ab203663be260416" in lines:
        kernels = ["fq4"]
    else:
        raise ValueError(f"{path}: missing expected scalar/NEON check")
    starts = [i for i, line in enumerate(lines) if line.startswith(("Run ", "Sensitivity:"))]
    expected = [f"Run {r} threads {t}" for r in range(1, 6)
                for t in ((1, 4) if r % 2 else (4, 1))]
    expected += [f"Sensitivity: threads {t}, 21 rounds" for t in (1, 4)]
    if [lines[i] for i in starts] != expected:
        raise ValueError(f"{path}: incomplete or unexpected run order")
    pairs = {(t, k): [] for t in (1, 4) for k in kernels}
    for i in starts:
        labels = [k + " neon" for k in kernels] + ["Q4_K (SKaiNET)"]
        rows = lines[i+2:i+2+len(labels)]
        if len(rows) != len(labels) or any(
            not row.strip().startswith(label + " ") for row, label in zip(rows, labels)
        ):
            raise ValueError(f"{path}: missing timing after {lines[i]}")
        *times, q = [float(row.split()[2]) for row in rows]
        if not all(0 < x < float("inf") for x in times + [q]):
            raise ValueError(f"{path}: invalid timing")
        t = int(lines[i].split("threads ")[1][0])
        for k, f, row in zip(kernels, times, rows):
            samples = pairs[t, k]
            if lines[i].startswith("Run "):
                samples.append((f, q, 100 * q / f))
            else:
                stats = " | ".join(summary(col) for col in zip(*samples))
                label = f"{path.stem} {k}" if len(kernels) > 1 else path.stem
                print(f"| {label} | {t} | {stats} | {f} / {q} / {row.split()[-1]} |")


for filename in sys.argv[1:] or [
    f"{host}{suffix}.txt" for suffix in ("-beta", "-control", "") for host in ("m1-pro", "spark")
]:
    report(Path(filename))
