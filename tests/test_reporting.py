"""Tests for the val/test reporting of the NC and text pipelines."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNERS = [ROOT / "nc" / "run-nc.py", ROOT / "text" / "run-text.py"]


@pytest.fixture(scope="module", params=RUNNERS, ids=["nc", "text"])
def runner(request):
    path = request.param
    spec = importlib.util.spec_from_file_location(f"reporting_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tune_text_failure_diagnostics_include_subprocess_tail():
    path = ROOT / "text" / "tune-text.py"
    spec = importlib.util.spec_from_file_location("tune_text", path)
    tune_text = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tune_text)

    results = {
        ("lr_e", 0.1): {
            "config": {"lr_e": 0.1},
            "runs": {
                1: {
                    "error": "no metrics (returncode=1)",
                    "tail": "RuntimeError: CUDA out of memory",
                }
            },
        }
    }
    message = tune_text.format_failures(results)

    assert "lr_e=0.1 seed=1: no metrics (returncode=1)" in message
    assert "RuntimeError: CUDA out of memory" in message


def make_results() -> dict:
    return {
        "cora": {
            "1": {
                "metrics": {
                    "last_train_acc": 99.0,
                    "last_val_acc": 78.0,
                    "test_acc": 81.0,
                }
            },
            "2": {
                "metrics": {
                    "last_train_acc": 98.0,
                    "last_val_acc": 80.0,
                    "test_acc": 83.0,
                }
            },
        },
        "disease_nc": {
            "1": {
                "metrics": {
                    "last_train_acc": 95.0,
                    "last_val_acc": 85.0,
                    "test_acc": 90.0,
                }
            }
        },
    }


def test_summarize_reports_val_and_test(runner):
    summary = runner.summarize(make_results())

    assert summary["cora"]["n"] == 2
    assert summary["cora"]["mean"] == pytest.approx(82.0)  # legacy test field
    assert summary["cora"]["metrics"]["last_val_acc"]["mean"] == pytest.approx(79.0)
    assert summary["cora"]["metrics"]["last_val_acc"]["std"] == pytest.approx(
        2**0.5
    )
    assert summary["cora"]["metrics"]["test_acc"]["mean"] == pytest.approx(82.0)
    assert summary["disease_nc"]["metrics"]["last_val_acc"]["std"] == 0.0


def test_summarize_skips_datasets_without_test_results(runner):
    summary = runner.summarize(
        {"cora": {"1": {"error": "timeout"}, "2": {"metrics": {"last_val_acc": 80.0}}}}
    )
    assert summary == {}


def test_paper_table_is_dataset_columns_with_mean_and_std(runner, tmp_path):
    summary = runner.summarize(make_results())
    path = tmp_path / "paper.tex"
    table = runner.write_paper_table(
        path, ["cora", "disease_nc"], summary, n_runs=2
    )

    assert r"\begin{tabular}{lcc}" in table
    assert "Split & cora & disease\\_nc" in table
    assert "Val accuracy & 79.00 $\\pm$ 1.41 & 85.00 $\\pm$ 0.00" in table
    assert "Test accuracy / Micro F1 & 82.00 $\\pm$ 1.41 & 90.00 $\\pm$ 0.00" in table
    assert "averaged over 2 run(s)" in path.read_text()
