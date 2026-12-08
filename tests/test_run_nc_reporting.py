"""Tests for the val/test reporting of ``nc/run-nc.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

RUN_NC = Path(__file__).resolve().parents[1] / "nc" / "run-nc.py"


@pytest.fixture(scope="module")
def run_nc():
    spec = importlib.util.spec_from_file_location("run_nc", RUN_NC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_summarize_reports_val_and_test(run_nc):
    summary = run_nc.summarize(make_results())

    assert summary["cora"]["n"] == 2
    assert summary["cora"]["mean"] == pytest.approx(82.0)  # legacy test field
    assert summary["cora"]["metrics"]["last_val_acc"]["mean"] == pytest.approx(79.0)
    assert summary["cora"]["metrics"]["last_val_acc"]["std"] == pytest.approx(
        2**0.5
    )
    assert summary["cora"]["metrics"]["test_acc"]["mean"] == pytest.approx(82.0)
    assert summary["disease_nc"]["metrics"]["last_val_acc"]["std"] == 0.0


def test_summarize_skips_datasets_without_test_results(run_nc):
    summary = run_nc.summarize(
        {"cora": {"1": {"error": "timeout"}, "2": {"metrics": {"last_val_acc": 80.0}}}}
    )
    assert summary == {}


def test_paper_table_is_dataset_columns_with_mean_and_std(run_nc, tmp_path):
    summary = run_nc.summarize(make_results())
    path = tmp_path / "paper.tex"
    table = run_nc.write_paper_table(
        path, ["cora", "disease_nc"], summary, n_runs=2
    )

    assert r"\begin{tabular}{lcc}" in table
    assert "Split & cora & disease\\_nc" in table
    assert "Val accuracy & 79.00 $\\pm$ 1.41 & 85.00 $\\pm$ 0.00" in table
    assert "Test accuracy / Micro F1 & 82.00 $\\pm$ 1.41 & 90.00 $\\pm$ 0.00" in table
    assert "averaged over 2 run(s)" in path.read_text()
