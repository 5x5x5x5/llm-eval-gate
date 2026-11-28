"""CLI and consulting decision-pack runner for llm-eval-gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from llm_eval_gate.core import (
    EvalSample,
    GatePolicy,
    ModelEconomicsSpec,
    audit_judge_calibration,
    compute_breakeven_table,
    evaluate_release_gate,
)


def run_consulting_demo(out_path: Path | None = None) -> dict[str, object]:
    """Run a realistic Possible Futures client engagement audit:
    1. Judge calibration check (catches a sycophantic/lenient judge before trusting its scores).
    2. Regression gate comparing Baseline Prompt vs. Fine-Tuned Candidate vs. Regressed Candidate.
    3. Build-vs-Buy monthly break-even table (Frontier API vs. Mid-Tier API vs. Fine-Tuned 8B on L4).
    """
    # 1. Judge calibration (40 human-labeled domain items: 30 pass, 10 fail)
    human = [True] * 30 + [False] * 10
    lenient_judge = [True] * 30 + [True] * 6 + [False] * 4  # over-passes 60% of real failures!
    calibrated_judge = [True] * 29 + [False] * 1 + [True] * 1 + [False] * 9
    cal_bad = audit_judge_calibration("uncalibrated_prompt_judge", human, lenient_judge)
    cal_good = audit_judge_calibration("rubric_calibrated_judge", human, calibrated_judge)

    # 2. Paired release gates (60 domain extraction items)
    baseline = [
        EvalSample(item_id=f"ex-{i}", passed=(i < 50), latency_ms=820.0 + (i % 7) * 35.0, cost_usd=0.0085)
        for i in range(60)
    ]
    # Candidate A: fine-tuned / structured pipeline improves accuracy (56/60), faster, cheaper, 0 critical failures
    cand_pass = [
        EvalSample(item_id=f"ex-{i}", passed=(i < 56), latency_ms=310.0 + (i % 5) * 20.0, cost_usd=0.0014)
        for i in range(60)
    ]
    # Candidate B: cheaper model introduces 2 critical safety failures & drops pass rate to 47/60
    cand_fail = [
        EvalSample(
            item_id=f"ex-{i}",
            passed=(i < 47),
            critical_failure=(i in (51, 52)),
            schema_valid=(i != 55),
            latency_ms=260.0 + (i % 4) * 15.0,
            cost_usd=0.0009,
        )
        for i in range(60)
    ]

    policy = GatePolicy()
    gate_good = evaluate_release_gate(baseline, cand_pass, policy)
    gate_bad = evaluate_release_gate(baseline, cand_fail, policy)

    # 3. Build-vs-buy economics (1,200 input / 350 output tokens per request)
    options = [
        ModelEconomicsSpec(
            name="frontier_api",
            quality_pass_rate=0.94,
            p95_latency_ms=1150,
            input_cost_per_1m_usd=3.00,
            output_cost_per_1m_usd=15.00,
        ),
        ModelEconomicsSpec(
            name="midtier_api_rag",
            quality_pass_rate=0.91,
            p95_latency_ms=640,
            input_cost_per_1m_usd=0.40,
            output_cost_per_1m_usd=1.60,
        ),
        ModelEconomicsSpec(
            name="finetuned_8b_selfhosted",
            quality_pass_rate=0.93,
            p95_latency_ms=390,
            fixed_monthly_hosting_usd=650.0,  # 1x L4/A10G dedicated inference node
            one_time_finetune_usd=3600.0,     # engineering + eval + GPU training amortized over 12 mo
            amortize_months=12,
        ),
    ]
    economics = compute_breakeven_table(options)

    report = {
        "judge_calibration": {
            "uncalibrated": cal_bad.model_dump(),
            "calibrated": cal_good.model_dump(),
        },
        "release_gates": {
            "strong_candidate": gate_good.model_dump(),
            "regressed_candidate": gate_bad.model_dump(),
        },
        "build_vs_buy_economics": [r.model_dump() for r in economics],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    out = Path(argv[0]) if argv else Path("evals/consulting_demo_results.json")
    report = run_consulting_demo(out)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
