"""Tests for llm-eval-gate statistical gates, judge calibration, and build-vs-buy economics."""

from __future__ import annotations

from pathlib import Path

from llm_eval_gate.cli import run_consulting_demo


def test_consulting_demo_gates_calibration_and_economics(tmp_path: Path) -> None:
    report = run_consulting_demo(tmp_path / "out.json")

    # 1. Judge calibration rejects lenient judge and passes calibrated judge
    assert report["judge_calibration"]["uncalibrated"]["calibrated_pass"] is False
    assert report["judge_calibration"]["calibrated"]["calibrated_pass"] is True
    assert report["judge_calibration"]["calibrated"]["cohens_kappa"] >= 0.85

    # 2. Release gates approve improved candidate and block regressed candidate
    good = report["release_gates"]["strong_candidate"]
    bad = report["release_gates"]["regressed_candidate"]
    assert good["approved"] is True
    assert good["delta_pp"] == 10.0
    assert good["mcnemar_exact_p"] < 0.05

    assert bad["approved"] is False
    assert any("HARD_GATE" in g for g in bad["failed_gates"])
    assert any("REGRESSION_GATE" in g for g in bad["failed_gates"])

    # 3. Economics crossover: midtier API wins at low volume; self-hosted fine-tune wins at 1M+ req/mo
    econ = {r["monthly_requests"]: r["cheapest_option"] for r in report["build_vs_buy_economics"]}
    assert econ[10_000] == "midtier_api_rag"
    assert econ[1_000_000] == "finetuned_8b_selfhosted"
