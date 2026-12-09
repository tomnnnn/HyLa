#!/usr/bin/env python3
"""Hyperparameter search for HyLa text classification (``text/TextHyLa.py``).

The shipped text hyperparameters live in

* ``hyper_parameters_transductive.json`` — ``{dataset: params}``, shared by all
  manifolds, and
* ``hyper_parameters_inductive.json`` — ``{dataset: {manifold: params}}``.

Those values were tuned for Poincare.  Lorentz uses a different Riemannian
optimizer (different ``rgrad``/``expm`` and embedding initialisation), so the
same learning rates are not necessarily good for it.  This script runs a grid
or random search over the parameters that ``TextHyLa.py`` understands and
writes a *manifold-specific* file that ``TextHyLa.py`` prefers when present:

* transductive: ``hyper_parameters_transductive_{manifold}.json``
* inductive:    ``hyper_parameters_inductive_{manifold}.json``

Both files use the flat ``{dataset: params}`` layout.  When they are missing,
``TextHyLa.py`` falls back to the shipped manifold-agnostic files.

Examples
--------
Tune R8 (transductive) for Lorentz with 20 random configurations and 3 seeds::

    python tune-text.py -dataset R8 -manifold lorentz \
        -seeds 1 2 3 -n-trials 20 -jobs 8

Tune every text dataset in inductive mode with a cheap screening stage::

    python tune-text.py -datasets R8 R52 ohsumed mr -manifold lorentz \
        -inductive -n-trials 20 -screen-epochs 40 -top-k 5 -jobs 8

Custom search space (JSON, see ``BASE_SEARCH_SPACE``)::

    python tune-text.py -dataset R8 -manifold lorentz \
        -search-space my_space.json -n-trials 40

The default space searches ``hyla_dim``, ``lambda_scale``, ``lr_e``, ``lr_c``
and ``epochs`` (plus ``order`` for transductive), while ``he_dim`` follows the
paper's per-dataset protocol: transductive ``mr`` uses 30 and every other
dataset uses 50; inductive datasets all use 50.  Add ``he_dim`` values to the
search space to tune it too, or pass ``-he_dim`` to force one value.

Selection uses ``last_val_acc`` by default because ``TextHyLa.py`` evaluates the
test set with the *final* model (unless ``-checkpoint`` early stopping is used),
so the final-epoch validation accuracy is the signal that matches the reported
test accuracy.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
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
PROCESSED_DIR = SCRIPT_DIR / "datasets" / "processed_data"

DEFAULT_DATASETS = ["R8", "R52", "ohsumed", "mr"]

# Parameters understood by `TextHyLa.py` (with -no_hyperparams).
TRANSDUCTIVE_KEYS = [
    "he_dim",
    "hyla_dim",
    "order",
    "lambda_scale",
    "lr_e",
    "lr_c",
    "epochs",
]

# `order` only affects the transductive SGC precomputation.
INDUCTIVE_KEYS = [
    "he_dim",
    "hyla_dim",
    "lambda_scale",
    "lr_e",
    "lr_c",
    "epochs",
]

BASE_SEARCH_SPACE = {
    "hyla_dim": [100, 250, 500],
    "lambda_scale": [0.01, 0.1],
    "lr_e": [0.001, 0.005, 0.01, 0.05, 0.1],
    "lr_c": [0.0001, 0.001, 0.01],
    "epochs": [200],
}

# The paper (Appendix E, Table 6) keeps d0=50 for both text settings, except
# transductive MR, which uses d0=30.
DEFAULT_HE_DIM = 50
DATASET_HE_DIMS = {
    "transductive": {"mr": 30},
    "inductive": {},
}


def dataset_he_dim(dataset: str, args: argparse.Namespace) -> int:
    if args.he_dim is not None:
        return args.he_dim
    mode = "inductive" if args.inductive else "transductive"
    return DATASET_HE_DIMS[mode].get(dataset, DEFAULT_HE_DIM)


GLOBAL_DEFAULTS = {
    "he_dim": 50,
    "hyla_dim": 100,
    "order": 2,
    "lambda_scale": 0.1,
    "lr_e": 0.005,
    "lr_c": 0.001,
    "epochs": 200,
}

# TextHyLa.py prints the final metrics as
# "|| last train_acc": 93.05%, ... "|| test_acc": 87.01%.
METRIC_RE = re.compile(
    r'"\|\|\s*'
    r"(last train_acc|best train_acc|last val_acc|best val_acc|test_acc)"
    r'"\s*:\s*([0-9.]+)%'
)

SELECT_METRICS = [
    "last_val_acc",
    "best_val_acc",
    "test_acc",
    "last_train_acc",
    "best_train_acc",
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
        description="Grid/random hyperparameter search for HyLa text classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-dataset",
        "-datasets",
        dest="datasets",
        nargs="+",
        default=["R8"],
        help=f"dataset(s) to tune (default: R8; all: {' '.join(DEFAULT_DATASETS)})",
    )
    parser.add_argument(
        "-manifold",
        default="poincare",
        choices=["poincare", "lorentz", "euclidean"],
        help="manifold to tune (default: poincare)",
    )
    parser.add_argument(
        "-model",
        default="hyla",
        choices=["hyla", "rff"],
        help="feature model (default: hyla)",
    )
    parser.add_argument(
        "-he_dim",
        type=int,
        default=None,
        help=(
            "force one hyperbolic embedding dimension for every dataset "
            "(default: paper protocol, transductive mr=30 and all others 50; "
            "inductive all 50). Add he_dim to the search space to tune it."
        ),
    )
    parser.add_argument(
        "-inductive",
        dest="inductive",
        action="store_true",
        default=False,
        help="tune the inductive setting instead of transductive",
    )
    parser.add_argument(
        "-seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="seeds averaged per configuration (default: 1 2 3)",
    )
    parser.add_argument(
        "-search-space",
        type=str,
        default=None,
        help="JSON file (or inline JSON) with the search space; defaults to a built-in space",
    )
    parser.add_argument(
        "-n-trials",
        type=int,
        default=20,
        help="number of random configurations (ignored with -grid or when it exceeds the grid size)",
    )
    parser.add_argument(
        "-grid",
        action="store_true",
        help="evaluate the full Cartesian product instead of random sampling",
    )
    parser.add_argument(
        "-screen-epochs",
        type=int,
        default=40,
        help=(
            "if >0, first screen every configuration for this many epochs "
            "(instead of its full epoch budget), then re-run only the top "
            "-top-k configurations at full fidelity; 0 disables screening "
            "(default: 40)"
        ),
    )
    parser.add_argument(
        "-screen-seeds",
        nargs="+",
        type=int,
        default=None,
        help="seeds used during the screening stage (default: the first -seeds value)",
    )
    parser.add_argument(
        "-top-k",
        type=int,
        default=5,
        help="number of configurations promoted from screening to full training (default: 5)",
    )
    parser.add_argument(
        "-search-seed",
        type=int,
        default=0,
        help="RNG seed used to sample random configurations (default: 0)",
    )
    parser.add_argument(
        "-select-metric",
        default="last_val_acc",
        choices=SELECT_METRICS,
        help="metric used to rank configurations (default: last_val_acc)",
    )
    parser.add_argument(
        "-jobs",
        type=int,
        default=1,
        help="number of training runs to execute in parallel (default: 1)",
    )
    parser.add_argument(
        "-gpus",
        nargs="+",
        type=int,
        default=None,
        help=(
            "GPU ids distributed round-robin across parallel runs, e.g. "
            "'-gpus 0 1 2 3'; overrides -gpu when given"
        ),
    )
    parser.add_argument(
        "-threads-per-job",
        type=int,
        default=0,
        help=(
            "BLAS/OMP threads per training run; 0 leaves the environment "
            "untouched, or uses 1 automatically when -jobs > 1 (default: 0)"
        ),
    )
    parser.add_argument(
        "-gpu",
        type=int,
        default=0,
        help="value forwarded to TextHyLa.py -gpu when -gpus is not used (default: 0; -1 for no GPU)",
    )
    parser.add_argument(
        "-timeout",
        type=float,
        default=0.0,
        help="per-run timeout in seconds; 0 means no timeout (default: 0)",
    )
    parser.add_argument(
        "-output",
        type=str,
        default=None,
        help=(
            "output JSON path (default: "
            "hyper_parameters_{transductive|inductive}_{manifold}.json next to TextHyLa.py)"
        ),
    )
    parser.add_argument(
        "-base",
        type=str,
        default=None,
        help="JSON used to fill defaults for parameters that are not searched",
    )
    parser.add_argument(
        "-fresh",
        action="store_true",
        help="do not merge with existing output file",
    )
    parser.add_argument(
        "-logdir",
        type=str,
        default=None,
        help="directory to store per-run logs (default: no per-run logs)",
    )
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
    parser.add_argument(
        "-dry-run",
        action="store_true",
        help="print the commands instead of running them",
    )
    parser.add_argument(
        "-no-progress",
        action="store_true",
        help="disable the tqdm progress bar / time estimate (useful for log files)",
    )
    parser.add_argument(
        "-verbose",
        action="store_true",
        help="also print one line per completed run (in addition to the progress bar)",
    )
    return parser.parse_args()


def mode_name(args: argparse.Namespace) -> str:
    return "inductive" if args.inductive else "transductive"


def tunable_keys(args: argparse.Namespace) -> list[str]:
    return INDUCTIVE_KEYS if args.inductive else TRANSDUCTIVE_KEYS


def default_search_space(args: argparse.Namespace) -> dict[str, list]:
    space = {key: list(values) for key, values in BASE_SEARCH_SPACE.items()}
    if not args.inductive:
        space["order"] = [2, 5]
    return space


def load_search_space(raw: str | None, args: argparse.Namespace) -> dict[str, list]:
    if raw is None:
        space = default_search_space(args)
    else:
        path = Path(raw)
        text = path.read_text() if path.is_file() else raw
        space = json.loads(text)

    if not isinstance(space, dict) or not space:
        raise SystemExit("search space must be a non-empty JSON object")

    allowed = tunable_keys(args)
    if args.inductive and "order" in space:
        print("note: ignoring 'order' in the search space (unused for inductive)")
        space.pop("order")

    unknown = sorted(set(space) - set(allowed))
    if unknown:
        raise SystemExit(
            f"unsupported search-space keys: {unknown}; "
            f"tunable keys are {allowed}"
        )
    for key, values in space.items():
        if not isinstance(values, (list, tuple)) or not values:
            raise SystemExit(f"search-space value for {key!r} must be a non-empty list")
        space[key] = list(values)
    return space


def with_he_dim(
    config: dict[str, object],
    dataset: str,
    args: argparse.Namespace,
    search_he_dim: bool,
) -> dict[str, object]:
    """Attach the paper's per-dataset embedding dimension to a configuration."""
    config = dict(config)
    if args.he_dim is not None:
        config["he_dim"] = args.he_dim
    elif not search_he_dim:
        config["he_dim"] = dataset_he_dim(dataset, args)
    return config


def enumerate_configs(
    space: dict[str, list], n_trials: int, full_grid: bool, rng_seed: int
) -> list[dict[str, object]]:
    keys = sorted(space)
    combinations = list(itertools.product(*(space[key] for key in keys)))
    configs = [dict(zip(keys, combo)) for combo in combinations]

    if full_grid or n_trials <= 0 or n_trials >= len(configs):
        return configs

    random.Random(rng_seed).shuffle(configs)
    return configs[:n_trials]


def processed_ok(dataset: str) -> bool:
    return all(
        (PROCESSED_DIR / f"ind.{dataset}.{suffix}").exists()
        for suffix in PROCESSED_SUFFIXES
    )


def ensure_preprocessed(dataset: str, args: argparse.Namespace) -> None:
    """Run the (seeded) text preprocessing when the graph is missing."""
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


def build_command(
    dataset: str,
    config: dict[str, object],
    seed: int,
    args: argparse.Namespace,
    gpu: int | None = None,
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
        "-no_hyperparams",
    ]
    if args.inductive:
        cmd.append("-inductive")
    for key in tunable_keys(args):
        if key in config:
            cmd.extend([f"-{key}", str(config[key])])
    return cmd


def parse_metrics(text: str) -> dict[str, float]:
    return {
        name.replace(" ", "_"): float(value)
        for name, value in METRIC_RE.findall(text)
    }


def run_one(
    dataset: str,
    config: dict[str, object],
    seed: int,
    args: argparse.Namespace,
    gpu: int | None = None,
) -> dict:
    cmd = build_command(dataset, config, seed, args, gpu=gpu)
    if args.dry_run:
        return {"dry_run": True, "cmd": cmd}

    # When several runs share the machine, one BLAS thread per run avoids
    # oversubscription and usually scales much better than letting every
    # process spawn OMP_NUM_THREADS threads.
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
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(SCRIPT_DIR),
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "elapsed": time.time() - started}

    elapsed = time.time() - started
    combined = proc.stdout + proc.stderr
    metrics = parse_metrics(combined)

    if args.logdir:
        logdir = Path(args.logdir)
        logdir.mkdir(parents=True, exist_ok=True)
        label = config_label(config)
        log_path = logdir / f"{dataset}__seed{seed}__{label}.log"
        log_path.write_text(combined)

    if not metrics or "test_acc" not in metrics:
        tail = "\n".join(combined.strip().splitlines()[-10:])
        return {
            "error": f"no metrics (returncode={proc.returncode})",
            "tail": tail,
            "elapsed": elapsed,
        }

    return {"metrics": metrics, "elapsed": elapsed}


def config_label(config: dict[str, object]) -> str:
    return "_".join(f"{key}={config[key]}" for key in sorted(config))


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("-inf"), 0.0
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def load_base_entry(
    dataset: str, args: argparse.Namespace, output_path: Path
) -> dict:
    candidates = []
    if args.base:
        candidates.append(Path(args.base))
    candidates.append(output_path)

    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if dataset in data and isinstance(data[dataset], dict):
            return dict(data[dataset])

    # Fall back to the shipped, manifold-agnostic tuning.
    if args.inductive:
        base_path = SCRIPT_DIR / "hyper_parameters_inductive.json"
        if base_path.exists():
            try:
                data = json.loads(base_path.read_text())
                entry = data.get(dataset, {}).get(args.manifold)
                if isinstance(entry, dict):
                    return dict(entry)
            except (json.JSONDecodeError, OSError):
                pass
    else:
        base_path = SCRIPT_DIR / "hyper_parameters_transductive.json"
        if base_path.exists():
            try:
                data = json.loads(base_path.read_text())
                entry = data.get(dataset)
                if isinstance(entry, dict):
                    return dict(entry)
            except (json.JSONDecodeError, OSError):
                pass
    return {}


def write_tuned(path: Path, dataset: str, entry: dict, fresh: bool) -> None:
    data = {}
    if path.exists() and not fresh:
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            data = {}
    data[dataset] = entry
    path.write_text(json.dumps(data, indent=1) + "\n")


def run_configs(
    dataset: str,
    configs: list[dict],
    seeds: list[int],
    args: argparse.Namespace,
    epochs_override: int | None = None,
    stage: str = "",
) -> dict[tuple, dict]:
    """Run every (config, seed) pair and return the raw per-run results.

    ``epochs_override`` lets the screening stage evaluate each configuration
    with a shorter budget without changing the configuration that is finally
    reported (the returned ``config`` is always the original one).
    """
    results: dict[tuple, dict] = {}
    tasks: list[tuple[dict, dict, int]] = []
    for config in configs:
        effective = dict(config)
        if epochs_override is not None:
            effective["epochs"] = epochs_override
        key = tuple(sorted(config.items()))
        results[key] = {"config": config, "runs": {}}
        for seed in seeds:
            tasks.append((config, effective, seed))

    desc = f"[{dataset}]{stage}"
    suffix = f" (epochs={epochs_override})" if epochs_override is not None else ""
    print(
        f"\n{desc} {len(configs)} configurations x {len(seeds)} seeds "
        f"= {len(tasks)} runs{suffix}",
        flush=True,
    )

    if args.dry_run:
        for _, effective, seed in tasks[:5]:
            gpu = args.gpus[0] if args.gpus else None
            print(
                "  " + " ".join(build_command(dataset, effective, seed, args, gpu=gpu))
            )
        if len(tasks) > 5:
            print(f"  ... and {len(tasks) - 5} more")
        return results

    best_run = float("-inf")
    progress = tqdm(
        total=len(tasks),
        desc=desc,
        unit="run",
        dynamic_ncols=True,
        disable=args.no_progress,
    )
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
            future_to_task = {}
            for index, (config, effective, seed) in enumerate(tasks):
                gpu = args.gpus[index % len(args.gpus)] if args.gpus else None
                future = executor.submit(run_one, dataset, effective, seed, args, gpu)
                future_to_task[future] = (config, seed)
            for future in as_completed(future_to_task):
                config, seed = future_to_task[future]
                key = tuple(sorted(config.items()))
                try:
                    outcome = future.result()
                except Exception as exc:  # noqa: BLE001 - keep tuning alive
                    outcome = {"error": repr(exc)}
                results[key]["runs"][seed] = outcome

                if (
                    "metrics" in outcome
                    and args.select_metric in outcome["metrics"]
                ):
                    metric_value = outcome["metrics"][args.select_metric]
                    best_run = max(best_run, metric_value)
                    status = f"{metric_value:.2f}"
                else:
                    status = f"FAILED ({outcome.get('error', 'unknown')})"

                if args.verbose:
                    tqdm.write(
                        f"{config_label(config)} seed={seed} -> {status}",
                        file=sys.stderr,
                    )
                progress.set_postfix_str(
                    f"last={status} best={best_run:.2f}", refresh=False
                )
                progress.update(1)
    finally:
        progress.close()

    return results


def build_leaderboard(
    results: dict[tuple, dict], args: argparse.Namespace
) -> list[dict]:
    leaderboard = []
    for entry in results.values():
        config = entry["config"]
        metric_values = [
            run["metrics"][args.select_metric]
            for run in entry["runs"].values()
            if "metrics" in run and args.select_metric in run["metrics"]
        ]
        test_values = [
            run["metrics"]["test_acc"]
            for run in entry["runs"].values()
            if "metrics" in run and "test_acc" in run["metrics"]
        ]
        if not metric_values:
            continue
        mean, std = mean_std(metric_values)
        test_mean, test_std = mean_std(test_values)
        leaderboard.append(
            {
                "config": config,
                "mean": mean,
                "std": std,
                "test_mean": test_mean,
                "test_std": test_std,
                "n": len(metric_values),
                "runs": {
                    str(seed): run.get("metrics", {"error": run.get("error")})
                    for seed, run in entry["runs"].items()
                },
            }
        )

    # Higher mean wins; lower std breaks ties.
    leaderboard.sort(key=lambda row: (row["mean"], -row["std"]), reverse=True)
    return leaderboard


def print_leaderboard(
    dataset: str, leaderboard: list[dict], args: argparse.Namespace, title: str = ""
) -> None:
    print(f"\n[{dataset}]{title} top configurations by mean {args.select_metric}:")
    for row in leaderboard[:10]:
        print(
            f"  {row['mean']:6.2f} +/- {row['std']:5.2f}  "
            f"(test {row['test_mean']:6.2f} +/- {row['test_std']:5.2f}, n={row['n']})  "
            f"{config_label(row['config'])}"
        )


def format_failures(
    results: dict[tuple, dict], limit: int = 3, tail_lines: int = 25
) -> str:
    """Return readable diagnostics for failed runs.

    ``run_configs`` keeps the subprocess tail for every failure.  Without
    this, an all-failed dataset only reported ``no metrics`` and the actual
    exception was lost.
    """
    details = []
    for entry in results.values():
        for seed, run in entry["runs"].items():
            if "metrics" in run:
                continue
            tail = (run.get("tail") or "").strip().splitlines()
            tail = "\n".join(f"    {line}" for line in tail[-tail_lines:])
            details.append(
                f"  {config_label(entry['config'])} seed={seed}: "
                f"{run.get('error', 'unknown')}"
                + (f"\n{tail}" if tail else "")
            )
            if len(details) >= limit:
                return "\n".join(details)
    return "\n".join(details) if details else "  (no failure details)"


def tune_dataset(dataset: str, configs: list[dict], args: argparse.Namespace) -> dict:
    if args.dry_run:
        run_configs(dataset, configs, args.seeds, args)
        return {"dry_run": True}

    if args.screen_epochs > 0 and len(configs) > args.top_k:
        screen_seeds = args.screen_seeds or args.seeds[:1]
        screen_results = run_configs(
            dataset,
            configs,
            screen_seeds,
            args,
            epochs_override=args.screen_epochs,
            stage=" screen",
        )
        screen_board = build_leaderboard(screen_results, args)
        if not screen_board:
            raise RuntimeError(
                f"all screening runs failed for dataset {dataset!r}\n"
                f"{format_failures(screen_results)}"
            )
        print_leaderboard(dataset, screen_board, args, title=" [screening]")

        survivors = [row["config"] for row in screen_board[: args.top_k]]
        print(
            f"\n[{dataset}] promoting {len(survivors)} configuration(s) "
            f"to full training with {len(args.seeds)} seed(s)"
        )
        final_results = run_configs(
            dataset, survivors, args.seeds, args, stage=" final"
        )
        leaderboard = build_leaderboard(final_results, args)
        if not leaderboard:
            raise RuntimeError(
                f"all final runs failed for dataset {dataset!r}\n"
                f"{format_failures(final_results)}"
            )
        print_leaderboard(dataset, leaderboard, args)
        return {
            "best": leaderboard[0],
            "leaderboard": leaderboard,
            "screening": screen_board,
        }

    results = run_configs(dataset, configs, args.seeds, args)
    leaderboard = build_leaderboard(results, args)
    if not leaderboard:
        raise RuntimeError(
            f"all runs failed for dataset {dataset!r}\n"
            f"{format_failures(results)}"
        )
    print_leaderboard(dataset, leaderboard, args)
    return {"best": leaderboard[0], "leaderboard": leaderboard}


def main() -> None:
    args = parse_args()
    space = load_search_space(args.search_space, args)
    search_he_dim = "he_dim" in space
    configs = enumerate_configs(space, args.n_trials, args.grid, args.search_seed)

    mode = mode_name(args)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = SCRIPT_DIR / f"hyper_parameters_{mode}_{args.manifold}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"mode={mode} manifold={args.manifold} model={args.model} "
        f"configs={len(configs)} seeds={args.seeds} jobs={args.jobs}"
    )
    print(f"search space: {json.dumps(space, sort_keys=True)}")
    print(f"output: {output_path}")
    if args.he_dim is not None and search_he_dim:
        print("note: -he_dim overrides the he_dim values in the search space")

    for dataset in args.datasets:
        ensure_preprocessed(dataset, args)

    for dataset in args.datasets:
        if search_he_dim:
            print(f"\n[{dataset}] he_dim: searching {space['he_dim']}")
        else:
            print(f"\n[{dataset}] he_dim={dataset_he_dim(dataset, args)}")
        dataset_configs = [
            with_he_dim(config, dataset, args, search_he_dim) for config in configs
        ]
        report = tune_dataset(dataset, dataset_configs, args)
        if args.dry_run:
            continue

        best = report["best"]
        base_entry = load_base_entry(dataset, args, output_path)
        entry = {}
        entry.update(GLOBAL_DEFAULTS)
        entry.update(base_entry)
        entry.update(best["config"])
        entry = {
            key: entry[key] for key in tunable_keys(args) if key in entry
        }

        write_tuned(output_path, dataset, entry, args.fresh)

        trials_path = output_path.with_name(
            f"{output_path.stem}_trials_{dataset}.json"
        )
        trials_payload = {"leaderboard": report["leaderboard"]}
        if "screening" in report:
            trials_payload["screening_leaderboard"] = report["screening"]
        trials_path.write_text(json.dumps(trials_payload, indent=1) + "\n")

        print(f"\n[{dataset}] best -> {entry}")
        print(f"[{dataset}] wrote {output_path} and {trials_path}")


if __name__ == "__main__":
    main()
