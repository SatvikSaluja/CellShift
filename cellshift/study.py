"""Run independent H5AD benchmarks and compare their measured results."""
import argparse
import html
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import pandas as pd


def jobs(config):
    data = json.loads(config.read_text())
    seen = set()
    for dataset in data["datasets"]:
        name = dataset["id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name in seen:
            raise ValueError(f"Invalid or duplicate dataset id {name}")
        seen.add(name)
        flags = dataset["args"]
        if any(flag.split("=")[0] in {"--out", "--download", "--inspect", "--representation"}
               for flag in flags):
            raise ValueError("Study controls the output location and representation")
        for method in data["representations"]:
            if method not in {"pca", "projection", "constant", "autoencoder"}:
                raise ValueError(f"Invalid method {method}")
            yield f"{name}-{method}", [*flags, "--representation", method]


def summarize(root, tasks):
    records = []
    for name, _ in tasks:
        path = root / name
        summary = json.loads((path / "summary.json").read_text())
        results = pd.read_csv(path / "benchmark.csv").set_index("model")
        records.append({
            "Run": name, "Dataset": summary["dataset"], "Pairs": summary["counts"]["test"],
            "Ensemble RMSE": results.loc["Low-rank ensemble", "rmse"],
            "Router RMSE": results.loc["Relative-error router", "rmse"],
            "Risk correlation": summary["spearman"], "Backend": summary["compute"]["jax_backend"],
            "Seconds": summary["compute"]["analysis_seconds"],
        })
    frame = pd.DataFrame(records)
    frame.to_csv(root / "comparison.csv", index=False)
    links = "".join(f'<li><a href="{row["Run"]}/site/index.html">{html.escape(row["Run"])}</a></li>'
                    for row in records)
    page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>CellShift | Study</title><style>body{{font:16px system-ui;margin:5%;color:#123e32}}
    div{{overflow:auto}}th,td{{padding:10px;border-bottom:1px solid #ccc;text-align:left}}</style>
    <h1>CellShift study</h1><p>Each dataset is fitted separately. Compare errors within the same expression scale and panel.</p>
    <div>{frame.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}")}</div>
    <h2>Run dashboards</h2><ul>{links}</ul><a href="comparison.csv">Download comparison</a>"""
    (root / "index.html").write_text(page)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--task", type=int)
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--list", action="store_true")
    args = parser.parse_args()
    tasks = list(jobs(args.config))
    if not tasks or len({job[0] for job in tasks}) != len(tasks):
        parser.error("Study requires distinct jobs")
    if args.list:
        for i, (name, _) in enumerate(tasks):
            print(i, name)
        return
    if args.task is not None and not 0 <= args.task < len(tasks):
        parser.error("Task index outside study")
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.collect:
        for i, (name, flags) in enumerate(tasks):
            if args.task is not None and args.task != i:
                continue
            destination = args.out / name
            if destination.exists():
                parser.error(f"Output already exists at {destination}. Use a fresh output directory.")
            with tempfile.TemporaryDirectory(dir=args.out) as staging:
                output = Path(staging) / "result"
                subprocess.run([sys.executable, "-m", "cellshift.run", *flags, "--out", str(output)], check=True)
                (output / "job.json").write_text(json.dumps(flags))
                output.rename(destination)
    if args.task is None:
        for name, flags in tasks:
            if json.loads((args.out / name / "job.json").read_text()) != flags:
                parser.error(f"Configuration changed for {name}")
        summarize(args.out, tasks)


if __name__ == "__main__":
    main()
