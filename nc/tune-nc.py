#!/usr/bin/env python3
"""Hyperparameter search for HyLa node classification (``nc/HyLa.py``).

The repository ships pre-tuned hyperparameters in
``hyper_parameters_{dim}d.json`` and applies them with ``-tuned``.  Those
files are *manifold agnostic*: the same values are reused for Poincare and
Lorentz.  The two manifolds use different Riemannian optimizers (different
``rgrad``/``expm`` and different embedding initialisation), so a learning
rate tuned for one is not necessarily good for the other.

This script runs a grid or random search over the parameters that ``-tuned``
understands, picks the configuration with the best mean validation accuracy
over several seeds, and writes a JSON file in the same format.  The output is
manifold specific, e.g. ``hyper_parameters_16d_lorentz.json``.  ``HyLa.py
-tuned`` prefers the manifold-specific file and falls back to the
manifold-agnostic one when it does not exist.

Examples
--------
Tune Cora for Lorentz with 30 random configurations and 3 seeds each::

    python tune-nc.py -dataset cora -manifold lorentz -he_dim 16 \
        -seeds 1 2 3 -n-trials 30 -jobs 8

Full grid for several datasets (``-grid`` ignores ``-n-trials``)::

    python tune-nc.py -datasets citeseer cora disease_nc pubmed airport \
        -manifold lorentz -grid -seeds 1 2 3 -jobs 8

``he_dim`` defaults to the paper protocol per dataset: 16 for every dataset
except ``reddit``, which uses 50 (Appendix E, Table 5).  Pass ``-he_dim 16``
to force a single dimension for all datasets.  Datasets with different
dimensions are written to their matching ``hyper_parameters_{dim}d...`` file.

Custom search space (JSON, see ``DEFAULT_SEARCH_SPACE``)::

    python tune-nc.py -dataset pubmed -manifold lorentz \
        -search-space my_space.json -n-trials 40

Speed things up with parallelism and a cheap screening stage::

    python tune-nc.py -dataset cora -manifold lorentz -he_dim 16 \
        -n-trials 100 -screen-epochs 20 -screen-seeds 1 -top-k 5 \
        -seeds 1 2 3 -jobs 16 -gpus 0 1 2 3

Selection uses ``last_val_acc`` by default because ``HyLa.py`` evaluates the
test set with the *final* model (unless ``-checkpoint`` early stopping is used),
so the best final-epoch validation accuracy is the signal that matches the
reported test accuracy.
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
HYLA_PY = SCRIPT_DIR / "HyLa.py"

# Parameters understood by `HyLa.py -tuned`, and therefore by this script.
TUNABLE_KEYS = [
    "hyla_dim",
    "order",
    "lambda_scale",
    "lr_e",
    "lr_c",
    "epochs",
]

# The paper (Appendix E, Table 5) uses a 16-dimensional hyperbolic space for
# every node-classification dataset except Reddit, which uses 50.
DEFAULT_HE_DIM = 16
DATASET_HE_DIMS = {"reddit": 50}


def dataset_he_dim(dataset: str, args: argparse.Namespace) -> int:
    if args.he_dim is not None:
        return args.he_dim
    return DATASET_HE_DIMS.get(dataset, DEFAULT_HE_DIM)


DEFAULT_SEARCH_SPACE = {
    "hyla_dim": [100, 250, 500],
    "order": [2, 5],
    "lambda_scale": [0.01, 0.1],
    "lr_e": [0.01, 0.05, 0.1, 0.5],
    "lr_c": [0.0001, 0.001, 0.01, 0.1],
    "epochs": [100],
}

GLOBAL_DEFAULTS = {
    "hyla_dim": 100,
    "order": 2,
    "lambda_scale": 0.1,
    "lr_e": 0.1,
    "lr_c": 0.1,
    "epochs": 100,
}

# HyLa.py prints the final metrics as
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid/random hyperparameter search for HyLa node classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-dataset",
        "-datasets",
        dest="datasets",
        nargs="+",
        default=["cora"],
        help="dataset(s) to tune (default: cora)",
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
            "hyperbolic embedding dimension; also used in the output filename "
            "(default: dataset-specific, following the paper: reddit=50, others=16)"
        ),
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
        default=30,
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
        default=0,
        help=(
            "if >0, first screen every configuration for this many epochs "
            "(instead of its full epoch budget), then re-run only the top "
            "-top-k configurations at full fidelity; 0 disables screening"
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
        help="value forwarded to HyLa.py -gpu when -gpus is not used (default: 0; -1 for no GPU)",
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
        help="output JSON path (default: hyper_parameters_{he_dim}d_{manifold}.json next to HyLa.py)",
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
        "-use-feats",
        dest="use_feats",
        action="store_true",
        default=None,
        help="force -use_feats for every dataset (default: dataset-specific)",
    )
    parser.add_argument(
        "-no-use-feats",
        dest="use_feats",
        action="store_false",
        help="force node-level features (disable -use_feats) for every dataset",
    )
    parser.add_argument(
        "-inductive",
        dest="inductive",
        action="store_true",
        default=None,
        help="force inductive training for every dataset (default: reddit only)",
    )
    parser.add_argument(
        "-transductive",
        dest="inductive",
        action="store_false",
        help="force transductive training for every dataset",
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


def load_search_space(raw: str | None) -> dict[str, list]:
    if raw is None:
        space = {k: list(v) for k, v in DEFAULT_SEARCH_SPACE.items()}
    else:
        path = Path(raw)
        text = path.read_text() if path.is_file() else raw
        space = json.loads(text)

    if not isinstance(space, dict) or not space:
        raise SystemExit("search space must be a non-empty JSON object")

    unknown = sorted(set(space) - set(TUNABLE_KEYS))
    if unknown:
        raise SystemExit(
            f"unsupported search-space keys: {unknown}; "
            f"tunable keys are {TUNABLE_KEYS}"
        )
    for key, values in space.items():
        if not isinstance(values, (list, tuple)) or not values:
            raise SystemExit(f"search-space value for {key!r} must be a non-empty list")
        space[key] = list(values)
    return space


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


def dataset_flags(dataset: str, args: argparse.Namespace) -> tuple[bool, bool]:
    """Return (use_feats, inductive), mirroring train-nc.sh defaults."""
    if dataset == "reddit":
        use_feats, inductive = True, True
    elif dataset == "airport":
        use_feats, inductive = False, False
    else:
        use_feats, inductive = True, False
    if args.use_feats is not None:
        use_feats = args.use_feats
    if args.inductive is not None:
        inductive = args.inductive
    return use_feats, inductive


def build_command(
    dataset: str,
    config: dict[str, object],
    seed: int,
    args: argparse.Namespace,
    gpu: int | None = None,
) -> list[str]:
    use_feats, inductive = dataset_flags(dataset, args)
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
        "-he_dim",
        str(dataset_he_dim(dataset, args)),
        "-seed",
        str(seed),
        "-gpu",
        str(args.gpu if gpu is None else gpu),
        "-quiet",
    ]
    if use_feats:
        cmd.append("-use_feats")
    if inductive:
        cmd.append("-inductive")
    for key in TUNABLE_KEYS:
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
    dataset: str, args: argparse.Namespace, output_path: Path, he_dim: int
) -> dict:
    candidates = []
    if args.base:
        candidates.append(Path(args.base))
    candidates.append(output_path)
    candidates.append(SCRIPT_DIR / f"hyper_parameters_{he_dim}d_{args.manifold}.json")
    candidates.append(SCRIPT_DIR / f"hyper_parameters_{he_dim}d.json")

    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if dataset in data and isinstance(data[dataset], dict):
            return dict(data[dataset])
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
            raise RuntimeError(f"all screening runs failed for dataset {dataset!r}")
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
            raise RuntimeError(f"all final runs failed for dataset {dataset!r}")
        print_leaderboard(dataset, leaderboard, args)
        return {
            "best": leaderboard[0],
            "leaderboard": leaderboard,
            "screening": screen_board,
        }

    results = run_configs(dataset, configs, args.seeds, args)
    leaderboard = build_leaderboard(results, args)
    if not leaderboard:
        raise RuntimeError(f"all runs failed for dataset {dataset!r}")
    print_leaderboard(dataset, leaderboard, args)
    return {"best": leaderboard[0], "leaderboard": leaderboard}


def main() -> None:
    args = parse_args()
    space = load_search_space(args.search_space)
    configs = enumerate_configs(space, args.n_trials, args.grid, args.search_seed)

    # Datasets can need different embedding dimensions (Reddit uses 50), and
    # ``-tuned`` selects the file by dimension.  Group the requested datasets
    # so each group writes to the matching ``hyper_parameters_{dim}d...`` file.
    groups: dict[int, list[str]] = {}
    for dataset in args.datasets:
        groups.setdefault(dataset_he_dim(dataset, args), []).append(dataset)

    output_override = Path(args.output) if args.output else None
    if output_override is not None and len(groups) > 1:
        raise SystemExit(
            "-output cannot be combined with datasets that use different "
            "embedding dimensions; leave -output unset so each group gets its "
            "own hyper_parameters_{dim}d... file"
        )

    print(
        f"manifold={args.manifold} model={args.model} "
        f"configs={len(configs)} seeds={args.seeds} jobs={args.jobs}"
    )
    print(f"search space: {json.dumps(space, sort_keys=True)}")

    for he_dim, group_datasets in groups.items():
        if output_override is not None:
            output_path = output_override
        else:
            output_path = (
                SCRIPT_DIR
                / f"hyper_parameters_{he_dim}d_{args.manifold}.json"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"he_dim={he_dim} datasets={' '.join(group_datasets)} "
            f"output={output_path}"
        )

        for dataset in group_datasets:
            report = tune_dataset(dataset, configs, args)
            if args.dry_run:
                continue

            best = report["best"]
            base_entry = load_base_entry(dataset, args, output_path, he_dim)
            entry = {}
            entry.update(GLOBAL_DEFAULTS)
            entry.update(base_entry)
            entry.update(best["config"])
            entry["he_dim"] = he_dim
            entry = {
                key: entry[key] for key in ["he_dim"] + TUNABLE_KEYS if key in entry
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
