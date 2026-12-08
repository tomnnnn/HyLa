#!/usr/bin/env python3
"""End-to-end HyLa text-classification pipeline.

This script does two things:

1. **Tune** the hyperparameters for the selected manifold with
   ``tune-text.py``.  The tuned values are written to
   ``hyper_parameters_{transductive|inductive}_{manifold}.json``, which
   ``TextHyLa.py`` picks up automatically (falling back to the shipped
   manifold-agnostic files when they do not exist).
2. **Train and benchmark** the tuned configuration by running ``TextHyLa.py``
   over several seeds for every dataset.  It reports the final validation and
   test accuracy as ``mean +/- std`` and writes a LaTeX table in the format of
   the paper (datasets as columns, mean ``+/-`` std per split).

Example
-------
Tune and benchmark Lorentz on every text dataset (transductive)::

    python run-text.py -manifold lorentz \
        -n-trials 20 -screen-epochs 40 -top-k 5 -tune-seeds 1 2 3 \
        -runs 10 -jobs 8

Inductive mode (add ``-inductive``)::

    python run-text.py -manifold lorentz -inductive \
        -n-trials 20 -screen-epochs 40 -top-k 5 -runs 10 -jobs 8

Benchmark an already-tuned configuration (no search)::

    python run-text.py -manifold lorentz -skip-tuning -runs 10

A smaller/faster run on one dataset::

    python run-text.py -datasets R8 -manifold lorentz \
        -n-trials 5 -screen-epochs 20 -top-k 2 -tune-seeds 1 -runs 3 -jobs 4

Preprocessing (``remove_words.py`` and ``build_graph.py``) is run
automatically when the processed graph is missing, using ``-preproc-seed``
(42 by default) so the train/val/test splits stay reproducible.  Pass
``-skip-preprocess`` to disable that.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
HYLA_PY = SCRIPT_DIR / "TextHyLa.py"
TUNE_PY = SCRIPT_DIR / "tune-text.py"
PROCESSED_DIR = SCRIPT_DIR / "datasets" / "processed_data"

DEFAULT_DATASETS = ["R8", "R52", "ohsumed", "mr"]

METRIC_RE = re.compile(
    r'"\|\|\s*'
    r"(last train_acc|best train_acc|last val_acc|best val_acc|test_acc)"
    r'"\s*:\s*([0-9.]+)%'
)

# Metrics with per-seed statistics in the summary and paper table.  The paper
# reports the final model (no early stopping), so the final-epoch validation
# accuracy is paired with the test accuracy of that same model.
REPORT_METRICS = ["last_train_acc", "last_val_acc", "test_acc"]

PAPER_METRICS = [
    ("last_val_acc", "Val accuracy"),
    ("test_acc", "Test accuracy / Micro F1"),
]

PROCESSED_SUFFIXES = [
    "B.adj",
    "BCD.adj",
    "train.x",
    "train.y",
    "val.x",
    "val.y",
    "test.x",
    "test.y",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune HyLa text hyperparameters, then report val/test mean and std in paper format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help=f"datasets to tune and benchmark (default: {' '.join(DEFAULT_DATASETS)})",
    )
    parser.add_argument(
        "-manifold",
        default="lorentz",
        choices=["poincare", "lorentz", "euclidean"],
        help="manifold to tune and benchmark (default: lorentz)",
    )
    parser.add_argument(
        "-model",
        default="hyla",
        choices=["hyla", "rff"],
        help="feature model (default: hyla)",
    )
    parser.add_argument(
        "-inductive",
        action="store_true",
        default=False,
        help="use the inductive setting instead of transductive",
    )
    parser.add_argument(
        "-both-modes",
        action="store_true",
        default=False,
        help="run the pipeline for transductive and inductive settings sequentially",
    )

    # ---- tuning stage -----------------------------------------------------
    parser.add_argument(
        "-skip-tuning",
        action="store_true",
        help="skip the search and benchmark the existing tuned JSON",
    )
    parser.add_argument(
        "-n-trials",
        type=int,
        default=20,
        help="number of random configurations during tuning (default: 20)",
    )
    parser.add_argument(
        "-grid",
        action="store_true",
        help="run the full search grid during tuning instead of random sampling",
    )
    parser.add_argument(
        "-search-space",
        default=None,
        help="JSON file or inline JSON with the tuning search space",
    )
    parser.add_argument(
        "-screen-epochs",
        type=int,
        default=40,
        help="epochs for the cheap screening stage; 0 disables it (default: 40)",
    )
    parser.add_argument(
        "-screen-seeds",
        nargs="+",
        type=int,
        default=None,
        help="seeds used during screening (default: the first -tune-seeds value)",
    )
    parser.add_argument(
        "-top-k",
        type=int,
        default=5,
        help="configurations promoted from screening to full training (default: 5)",
    )
    parser.add_argument(
        "-tune-seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="seeds averaged per configuration during tuning (default: 1 2 3)",
    )

    # ---- benchmark stage --------------------------------------------------
    parser.add_argument(
        "-runs",
        type=int,
        default=10,
        help="number of benchmark runs per dataset (default: 10)",
    )
    parser.add_argument(
        "-seeds",
        nargs="+",
        type=int,
        default=None,
        help="explicit benchmark seeds; overrides -runs",
    )
    parser.add_argument(
        "-resume",
        action="store_true",
        help="skip (dataset, seed) pairs already present in the checkpoint",
    )

    # ---- preprocessing ----------------------------------------------------
    parser.add_argument(
        "-skip-preprocess",
        action="store_true",
        help="do not run remove_words.py/build_graph.py when processed data is missing",
    )
    parser.add_argument(
        "-preproc-seed",
        type=int,
        default=42,
        help="seed passed to build_graph.py during preprocessing (default: 42)",
    )

    # ---- execution --------------------------------------------------------
    parser.add_argument(
        "-jobs",
        type=int,
        default=1,
        help="number of parallel training runs (default: 1)",
    )
    parser.add_argument(
        "-gpus",
        nargs="+",
        type=int,
        default=None,
        help="GPU ids distributed round-robin across parallel runs, e.g. '-gpus 0 1 2 3'",
    )
    parser.add_argument(
        "-threads-per-job",
        type=int,
        default=0,
        help="BLAS/OMP threads per run; 0 uses 1 automatically when -jobs > 1",
    )
    parser.add_argument(
        "-gpu",
        type=int,
        default=0,
        help="value forwarded to TextHyLa.py -gpu when -gpus is not used (default: 0)",
    )
    parser.add_argument(
        "-timeout",
        type=float,
        default=0.0,
        help="per-run timeout in seconds; 0 means no timeout (default: 0)",
    )
    parser.add_argument(
        "-dry-run",
        action="store_true",
        help="print the commands instead of running them",
    )
    parser.add_argument(
        "-no-progress",
        action="store_true",
        help="disable tqdm progress bars",
    )
    parser.add_argument(
        "-verbose",
        action="store_true",
        help="print a line per completed benchmark run",
    )

    # ---- outputs ----------------------------------------------------------
    parser.add_argument(
        "-tag",
        default=None,
        help="optional suffix for the output filenames",
    )
    parser.add_argument(
        "-results",
        default=None,
        help="results log path (default: results_{mode}_{manifold}[_{tag}].txt)",
    )
    parser.add_argument(
        "-summary",
        default=None,
        help="summary JSON path (default: summary_{mode}_{manifold}[_{tag}].json)",
    )
    parser.add_argument(
        "-paper",
        default=None,
        help=(
            "paper-format LaTeX table path "
            "(default: paper_{mode}_{manifold}[_{tag}].tex)"
        ),
    )
    parser.add_argument(
        "-fresh",
        action="store_true",
        help="ignore/overwrite an existing benchmark checkpoint",
    )
    return parser.parse_args()


def mode_name(args: argparse.Namespace) -> str:
    return "inductive" if args.inductive else "transductive"


def tuned_path(args: argparse.Namespace) -> Path:
    return SCRIPT_DIR / f"hyper_parameters_{mode_name(args)}_{args.manifold}.json"


def parse_metrics(text: str) -> dict[str, float]:
    return {
        name.replace(" ", "_"): float(value)
        for name, value in METRIC_RE.findall(text)
    }


def file_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def processed_ok(dataset: str) -> bool:
    return all(
        (PROCESSED_DIR / f"ind.{dataset}.{suffix}").exists()
        for suffix in PROCESSED_SUFFIXES
    )


def ensure_preprocessed(dataset: str, args: argparse.Namespace) -> None:
    if processed_ok(dataset):
        return
    if args.skip_preprocess:
        raise SystemExit(
            f"processed data for {dataset!r} is missing; run "
            f"'python remove_words.py --dataset {dataset}' and "
            f"'python build_graph.py --dataset {dataset} --seed {args.preproc_seed}' "
            "first, or drop -skip-preprocess"
        )

    commands = [
        [sys.executable, "-u", "remove_words.py", "--dataset", dataset],
        [
            sys.executable,
            "-u",
            "build_graph.py",
            "--dataset",
            dataset,
            "--seed",
            str(args.preproc_seed),
        ],
    ]
    if args.dry_run:
        for cmd in commands:
            print("  " + " ".join(cmd))
        return

    print(f"[{dataset}] processed data missing; running preprocessing", flush=True)
    for cmd in commands:
        subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR))


def run_subprocess(cmd: list[str], args: argparse.Namespace):
    threads = args.threads_per_job
    if threads <= 0 and args.jobs > 1:
        threads = 1
    env = os.environ.copy()
    if threads > 0:
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[var] = str(threads)

    timeout = args.timeout if args.timeout and args.timeout > 0 else None
    started = time.time()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(SCRIPT_DIR),
        env=env,
    )
    return proc, time.time() - started


def build_tune_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(TUNE_PY),
        "-datasets",
        *args.datasets,
        "-manifold",
        args.manifold,
        "-model",
        args.model,
        "-seeds",
        *[str(seed) for seed in args.tune_seeds],
        "-n-trials",
        str(args.n_trials),
        "-screen-epochs",
        str(args.screen_epochs),
        "-top-k",
        str(args.top_k),
        "-jobs",
        str(args.jobs),
        "-gpu",
        str(args.gpu),
        "-timeout",
        str(args.timeout),
        "-preproc-seed",
        str(args.preproc_seed),
    ]
    if args.inductive:
        cmd.append("-inductive")
    if args.grid:
        cmd.append("-grid")
    if args.search_space:
        cmd.extend(["-search-space", args.search_space])
    if args.screen_seeds:
        cmd.extend(["-screen-seeds", *[str(seed) for seed in args.screen_seeds]])
    if args.gpus:
        cmd.extend(["-gpus", *[str(gpu) for gpu in args.gpus]])
    if args.threads_per_job:
        cmd.extend(["-threads-per-job", str(args.threads_per_job)])
    if args.skip_preprocess:
        cmd.append("-skip-preprocess")
    if args.no_progress:
        cmd.append("-no-progress")
    if args.verbose:
        cmd.append("-verbose")
    return cmd


def build_hyla_command(
    dataset: str, seed: int, args: argparse.Namespace, gpu: int | None = None
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(HYLA_PY),
        "-dataset",
        dataset,
        "-manifold",
        args.manifold,
        "-model",
        args.model,
        "-seed",
        str(seed),
        "-gpu",
        str(args.gpu if gpu is None else gpu),
        "-quiet",
    ]
    if args.inductive:
        cmd.append("-inductive")
    return cmd


def run_benchmark_one(
    dataset: str, seed: int, args: argparse.Namespace, gpu: int | None = None
) -> dict:
    cmd = build_hyla_command(dataset, seed, args, gpu=gpu)
    if args.dry_run:
        return {"dry_run": True, "cmd": cmd}

    try:
        proc, elapsed = run_subprocess(cmd, args)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}

    combined = proc.stdout + proc.stderr
    metrics = parse_metrics(combined)
    if not metrics or "test_acc" not in metrics:
        tail = "\n".join(combined.strip().splitlines()[-10:])
        return {
            "error": f"no metrics (returncode={proc.returncode})",
            "tail": tail,
            "elapsed": elapsed,
        }
    return {"metrics": metrics, "elapsed": elapsed}


def check_tuned_coverage(path: Path, datasets: list[str]) -> None:
    if not path.exists():
        print(
            f"WARNING: {path.name} does not exist; TextHyLa.py will fall back "
            "to the shipped hyper-parameters."
        )
        return
    try:
        tuned = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        print(f"WARNING: could not read {path}.")
        return
    missing = [dataset for dataset in datasets if dataset not in tuned]
    if missing:
        print(
            f"WARNING: {path.name} has no entry for {missing}; those will use "
            "the fallback hyper-parameters."
        )


def metric_stats(values: list[float]) -> dict:
    """Return summary statistics for one metric over several seeds."""
    n = len(values)
    mean = statistics.mean(values)
    variance = statistics.variance(values) if n > 1 else 0.0
    std = statistics.stdev(values) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "variance": variance,
        "std": std,
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def summarize(results: dict[str, dict[str, dict]]) -> dict[str, dict]:
    """Summarize final train/val/test metrics for every dataset.

    The top-level ``mean``/``std``/... fields remain the test-accuracy
    statistics for backwards compatibility; the per-metric breakdown lives
    under ``metrics``.
    """
    summary = {}
    for dataset, seed_runs in results.items():
        values_by_metric: dict[str, list[float]] = {
            key: [] for key in REPORT_METRICS
        }
        for run in seed_runs.values():
            metrics = run.get("metrics")
            if not metrics:
                continue
            for key in values_by_metric:
                if key in metrics:
                    values_by_metric[key].append(metrics[key])

        if not values_by_metric["test_acc"]:
            continue

        stats = {
            key: metric_stats(values)
            for key, values in values_by_metric.items()
            if values
        }
        test = stats["test_acc"]
        summary[dataset] = {
            "n": test["n"],
            "mean": test["mean"],
            "variance": test["variance"],
            "std": test["std"],
            "min": test["min"],
            "max": test["max"],
            "values": test["values"],
            "metrics": stats,
        }
    return summary


def write_results_log(
    path: Path, datasets: list[str], results: dict[str, dict[str, dict]]
) -> None:
    lines = []
    for dataset in datasets:
        lines.append(dataset)
        seed_runs = results.get(dataset, {})
        for seed in sorted(seed_runs, key=int):
            run = seed_runs[seed]
            metrics = run.get("metrics")
            if not metrics:
                continue
            lines.append(f"seed={seed}")
            lines.append(
                f'"|| last train_acc": {metrics.get("last_train_acc", float("nan")):.2f}%, '
                f'"|| best train_acc": {metrics.get("best_train_acc", float("nan")):.2f}%, '
                f'"|| last val_acc": {metrics.get("last_val_acc", float("nan")):.2f}%, '
                f'"|| best val_acc": {metrics.get("best_val_acc", float("nan")):.2f}%, '
                f'"|| test_acc": {metrics.get("test_acc", float("nan")):.2f}%.'
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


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


def format_mean_std(stats: dict | None) -> str:
    if not stats:
        return "--"
    return f"{stats['mean']:.2f} $\\pm$ {stats['std']:.2f}"


def write_paper_table(
    path: Path,
    datasets: list[str],
    summary: dict[str, dict],
    n_runs: int,
) -> str:
    """Write a paper-style LaTeX table and return its tabular body.

    Mirrors the paper tables: datasets are columns and each cell is
    ``mean +/- std`` over the benchmark runs.  Both the final validation and
    final test accuracy are reported.
    """
    lines = [
        r"\begin{tabular}{l" + "c" * len(datasets) + "}",
        r"\toprule",
        " & ".join(["Split", *[latex_escape(name) for name in datasets]]) + r" \\",
        r"\midrule",
    ]
    for key, label in PAPER_METRICS:
        cells = [
            format_mean_std(summary.get(dataset, {}).get("metrics", {}).get(key))
            for dataset in datasets
        ]
        lines.append(" & ".join([label, *cells]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])

    comment = (
        f"% Accuracy (%) averaged over {n_runs} run(s); "
        "entries are mean $\\pm$ std.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(comment + "\n".join(lines) + "\n")
    return "\n".join(lines)


def print_summary(summary: dict[str, dict], datasets: list[str]) -> None:
    print("\nFinal benchmark results (final epoch)")
    print(
        f"{'dataset':<14} {'n':>3}  {'val mean +/- std':>17}  "
        f"{'test mean +/- std':>18}"
    )
    print("-" * 60)
    for dataset in datasets:
        if dataset not in summary:
            print(f"{dataset:<14} {0:>3}  (no successful runs)")
            continue
        row = summary[dataset]
        val = row["metrics"].get("last_val_acc")
        test = row["metrics"]["test_acc"]

        def fmt(stats: dict | None) -> str:
            if not stats:
                return "--"
            return f"{stats['mean']:.2f} +/- {stats['std']:.2f}"

        print(f"{dataset:<14} {row['n']:>3}  {fmt(val):>17}  {fmt(test):>18}")
    present = [summary[dataset]["mean"] for dataset in datasets if dataset in summary]
    if present:
        print("-" * 60)
        print(
            f"{'overall test (mean of dataset means)':<38} "
            f"{statistics.mean(present):7.2f}"
        )


def run_pipeline(args: argparse.Namespace) -> None:
    datasets = list(dict.fromkeys(args.datasets))
    seeds = args.seeds if args.seeds else list(range(1, args.runs + 1))
    seeds = list(dict.fromkeys(seeds))

    mode = mode_name(args)
    tag = f"_{args.tag}" if args.tag else ""

    def output_path(raw: str | None, default_name: str) -> Path:
        if not raw:
            return SCRIPT_DIR / default_name
        path = Path(raw)
        if args.both_modes:
            return path.with_name(f"{path.stem}_{mode}{path.suffix}")
        return path

    results_path = output_path(
        args.results, f"results_{mode}_{args.manifold}{tag}.txt"
    )
    summary_path = output_path(
        args.summary, f"summary_{mode}_{args.manifold}{tag}.json"
    )
    paper_path = output_path(
        args.paper, f"paper_{mode}_{args.manifold}{tag}.tex"
    )
    checkpoint_path = SCRIPT_DIR / f"benchmark_{mode}_{args.manifold}{tag}.json"
    tuned = tuned_path(args)

    print("=" * 70)
    print("HyLa text-classification pipeline")
    print("=" * 70)
    print(f"mode     : {mode}")
    print(f"manifold : {args.manifold}")
    print(f"model    : {args.model}")
    print(f"datasets : {' '.join(datasets)}")
    print(f"seeds    : {' '.join(str(seed) for seed in seeds)}")
    print(f"tuned    : {tuned.name}")
    print(f"results  : {results_path}")
    print(f"summary  : {summary_path}")
    print(f"paper    : {paper_path}")

    # ---- stage 1: tuning --------------------------------------------------
    if args.skip_tuning:
        print("\n[1/2] Tuning skipped (-skip-tuning)")
        for dataset in datasets:
            ensure_preprocessed(dataset, args)
        check_tuned_coverage(tuned, datasets)
    else:
        print("\n[1/2] Tuning")
        tune_cmd = build_tune_command(args)
        if args.dry_run:
            print("  " + " ".join(tune_cmd))
        else:
            subprocess.run(tune_cmd, check=True, cwd=str(SCRIPT_DIR))
            check_tuned_coverage(tuned, datasets)

    # ---- stage 2: benchmark ----------------------------------------------
    print("\n[2/2] Benchmark")
    checkpoint = {
        "mode": mode,
        "manifold": args.manifold,
        "model": args.model,
        "tuned_sha256": file_digest(tuned),
        "seeds": seeds,
        "results": {},
    }

    if args.resume and checkpoint_path.exists() and not args.fresh:
        try:
            existing = json.loads(checkpoint_path.read_text())
        except (json.JSONDecodeError, OSError):
            existing = None
        if existing and all(
            existing.get(key) == checkpoint[key]
            for key in ("mode", "manifold", "model", "tuned_sha256")
        ):
            checkpoint["results"] = existing.get("results", {})
            print(f"  resuming from {checkpoint_path.name}")
        else:
            print(
                f"  ignoring {checkpoint_path.name}: mode/manifold/model or "
                "tuned hyper-parameters changed"
            )

    todo = {
        dataset: [
            seed
            for seed in seeds
            if str(seed) not in checkpoint["results"].get(dataset, {})
        ]
        for dataset in datasets
    }
    total_todo = sum(len(dataset_seeds) for dataset_seeds in todo.values())
    if total_todo == 0:
        print("  all benchmark runs already completed")
    else:
        print(
            f"  {total_todo} run(s) to execute "
            f"({len(datasets)} dataset(s) x {len(seeds)} seed(s), skipping completed)"
        )

    if args.dry_run:
        for dataset in datasets:
            for seed in todo[dataset]:
                gpu = args.gpus[0] if args.gpus else None
                print(
                    "  "
                    + " ".join(build_hyla_command(dataset, seed, args, gpu=gpu))
                )
        return

    progress = tqdm(
        total=total_todo,
        desc="benchmark",
        unit="run",
        dynamic_ncols=True,
        disable=args.no_progress,
    )
    try:
        for dataset in datasets:
            dataset_seeds = todo[dataset]
            if not dataset_seeds:
                continue
            checkpoint["results"].setdefault(dataset, {})

            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
                future_to_seed = {}
                for index, seed in enumerate(dataset_seeds):
                    gpu = args.gpus[index % len(args.gpus)] if args.gpus else None
                    future = executor.submit(
                        run_benchmark_one, dataset, seed, args, gpu
                    )
                    future_to_seed[future] = seed

                for future in as_completed(future_to_seed):
                    seed = future_to_seed[future]
                    try:
                        outcome = future.result()
                    except Exception as exc:  # noqa: BLE001 - keep going
                        outcome = {"error": repr(exc)}
                    checkpoint["results"][dataset][str(seed)] = outcome
                    save_json(checkpoint_path, checkpoint)

                    if "metrics" in outcome:
                        status = f"{outcome['metrics']['test_acc']:.2f}"
                    else:
                        status = f"FAILED ({outcome.get('error', 'unknown')})"
                    if args.verbose:
                        tqdm.write(
                            f"{dataset} seed={seed} -> {status}", file=sys.stderr
                        )
                    progress.set_postfix_str(
                        f"{dataset} last={status}", refresh=False
                    )
                    progress.update(1)
    finally:
        progress.close()

    # ---- report -----------------------------------------------------------
    summary = summarize(checkpoint["results"])
    write_results_log(results_path, datasets, checkpoint["results"])
    paper_table = write_paper_table(
        paper_path,
        datasets,
        summary,
        n_runs=len(seeds),
    )
    save_json(
        summary_path,
        {
            "mode": mode,
            "manifold": args.manifold,
            "model": args.model,
            "seeds": seeds,
            "datasets": summary,
            "overall_mean_of_dataset_means": (
                statistics.mean(row["mean"] for row in summary.values())
                if summary
                else None
            ),
        },
    )

    print_summary(summary, datasets)
    print("\nPaper-format table")
    print(paper_table)
    print(f"\nWrote {results_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {paper_path}")
    print(f"Wrote {checkpoint_path}")


def main() -> None:
    args = parse_args()
    modes = [False, True] if args.both_modes else [args.inductive]
    for inductive in modes:
        args.inductive = inductive
        run_pipeline(args)


if __name__ == "__main__":
    main()
