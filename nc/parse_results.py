#!/usr/bin/env python3
"""Parse the logged NC results and report mean test accuracy per dataset.

The log format is a flat sequence of blocks:

    <dataset name>
    [seed=<n>]
    "|| last train_acc": ..., "|| best train_acc": ...,
    "|| last val_acc": ..., "|| best val_acc": ...,
    "|| test_acc": ...%.

Dataset names are lines without metrics, ``seed=`` lines are annotations, and
metric lines carry a ``test_acc`` percentage. Trailing incomplete blocks (for
example ``seed=3`` without a result line) are simply skipped.

Usage:
    python parse_results.py [results_lorentz.txt] [--metric test_acc]
"""

from __future__ import annotations

import argparse
import re
import statistics
from pathlib import Path

METRIC_RE = re.compile(r'"?\|\|?\s*(?P<name>\w+_acc)"?\s*:\s*(?P<value>[\d.]+)%')
SEED_RE = re.compile(r"^\s*seed\s*[=: ]\s*(\d+)\s*$", re.IGNORECASE)


def parse_results(path: str | Path, metric: str = "test_acc") -> dict[str, list[float]]:
    """Return ``{dataset: [accuracy, ...]}`` for ``metric`` from the log."""
    results: dict[str, list[float]] = {}
    current: str | None = None

    for raw_line in Path(path).read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if SEED_RE.match(line):
            continue

        metrics = {m["name"]: float(m["value"]) for m in METRIC_RE.finditer(line)}
        if metrics:
            if current is None:
                raise ValueError(f"metric line before any dataset header: {line!r}")
            if metric in metrics:
                results[current].append(metrics[metric])
        else:
            current = line
            results.setdefault(current, [])

    return results


def summarize(results: dict[str, list[float]]) -> None:
    """Print mean, variance, standard deviation and n for each dataset."""
    print(f"{'dataset':<20} {'n':>3}  {'mean':>7}  {'std':>6}  {'var':>7}  mean ± std")
    print("-" * 66)
    for name, values in results.items():
        n = len(values)
        if n == 0:
            print(f"{name:<20} {n:>3}  (no results)")
            continue
        mean = statistics.mean(values)
        # Sample variance/std (ddof=1); falls back to 0 for a single run.
        std = statistics.stdev(values) if n > 1 else 0.0
        var = statistics.variance(values) if n > 1 else 0.0
        print(f"{name:<20} {n:>3}  {mean:7.2f}  {std:6.2f}  {var:7.2f}  {mean:.2f} ± {std:.2f}")


def latex_escape(text: str) -> str:
    """Escape characters that are special in LaTeX."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def summarize_latex(results: dict[str, list[float]], metric: str) -> None:
    """Print a booktabs table with mean ± std per dataset."""
    header = metric.replace("_", " ").capitalize() + " (%)"
    print(r"\begin{tabular}{lrr}")
    print(r"\toprule")
    print(rf"Dataset & {header} & $n$ \\")
    print(r"\midrule")
    for name, values in results.items():
        n = len(values)
        if n == 0:
            print(rf"{latex_escape(name)} & -- & 0 \\")
            continue
        mean = statistics.mean(values)
        std = statistics.stdev(values) if n > 1 else 0.0
        print(rf"{latex_escape(name)} & {mean:.2f} $\pm$ {std:.2f} & {n} \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=Path(__file__).with_name("results_lorentz.txt"),
        type=Path,
        help="results log to parse (default: results_lorentz.txt next to this script)",
    )
    parser.add_argument(
        "--metric",
        default="test_acc",
        choices=["last_train_acc", "best_train_acc", "last_val_acc", "best_val_acc", "test_acc"],
        help="accuracy field to aggregate (default: test_acc)",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="print a LaTeX table (booktabs) instead of plain text",
    )
    args = parser.parse_args()

    results = parse_results(args.path, args.metric)
    if args.latex:
        summarize_latex(results, args.metric)
    else:
        summarize(results)


if __name__ == "__main__":
    main()
