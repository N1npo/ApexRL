"""Aggregate independent runs, preserving individual phases and diagnostic repeats."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

METRICS = ("fps", "p50", "p95", "late", "rt", "cpu", "rss")


def read_runs(root):
    for path in sorted(root.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf8"))
        if "windows" not in result:
            continue
        case, slot, backend = path.stem.split("-")
        if (result["device"] == "CPU") != (backend == "cpu"):
            raise ValueError(f"{path}: wrong backend")
        with path.with_suffix(".jsonl").open(encoding="utf8") as f:
            frames = [json.loads(line) for line in f]
        for window, metrics in result["windows"].items():
            if not metrics:
                continue
            group = [
                r
                for r in frames
                if window == "all" or (5 <= r["sim"] < 60 if window == "standard" else r["tag"] == window)
            ]
            if len(group) - 1 != metrics["n"]:
                raise ValueError(f"{path}: window length")
            yield dict(
                case=case,
                slot=slot,
                backend=backend,
                window=window,
                **metrics,
                rss=result["rss"],
                before=result["rss_before"],
                peak=result["peak"],
                first=result["first"],
                prepare=result["setup_ms"],
                device=str(result["device"]),
                gpu_busy=result["gpu_busy"],
                gpu_reason=result["gpu_reason"],
                **{
                    k: mean(r[k] for r in group if k in r) if k in group[0] else None
                    for k in ("bytes", "hud_ms", "transfer_ms", "wait", "work")
                },
            )


def aggregate(runs, case, window, slots):
    groups = [
        [
            r
            for r in runs
            if r["case"] == case and r["window"] == window and r["backend"] == backend and r["slot"] in slots
        ]
        for backend in ("cpu", "gl")
    ]
    for group in groups:
        if sorted(r["slot"] for r in group) != sorted(slots):
            raise ValueError(f"Incomplete pair for {case} {window} {slots}")
    a, b = ({k: median(r[k] for r in group) for k in METRICS} for group in groups)
    return dict(
        case=case,
        window=window,
        pairs=len(slots),
        sample="single" if len(slots) == 1 else "median",
        **{f"{name}_{key}": data[key] for name, data in (("cpu", a), ("gl", b)) for key in METRICS},
        **{
            f"{name}_{key}_{bound}": fn(r[key] for r in group)
            for name, group in zip(("cpu", "gl"), groups)
            for key in METRICS
            for bound, fn in (("min", min), ("max", max))
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    runs = list(read_runs(args.root))
    summaries = []
    for case in ("day", "wide", "long"):
        for window in sorted({r["window"] for r in runs if r["case"] == case}):
            for slots in (
                [["4A", "4B", "4C"], ["2A"], ["driverA"]] if case == "long" else [["4A", "4B", "4C"]]
            ):
                summaries.append(dict(roster=slots[0][:-1], **aggregate(runs, case, window, slots)))
    for name, rows in [("runs", runs), ("summary", summaries)]:
        with (args.root / f"{name}.csv").open("w", encoding="utf8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
