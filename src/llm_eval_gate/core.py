"""Statistical regression gates, Cohen's kappa judge calibration, and build-vs-buy Pareto economics."""

from __future__ import annotations

import math
import random
from statistics import median

from pydantic import BaseModel, Field


class EvalSample(BaseModel):
    item_id: str
    passed: bool
    critical_failure: bool = False
    schema_valid: bool = True
    latency_ms: float
    cost_usd: float


class GatePolicy(BaseModel):
    min_pass_rate: float = 0.85
    max_critical_failures: int = 0
    min_schema_valid_rate: float = 0.99
    max_p95_latency_ms: float = 1500.0
    max_cost_per_1k_usd: float = 10.0
    max_regression_pp: float = 1.0  # fail if candidate drops > 1.0 percentage point below baseline


class GateCheckResult(BaseModel):
    approved: bool
    baseline_pass_rate: float
    candidate_pass_rate: float
    delta_pp: float
    bootstrap_ci95_pp: tuple[float, float]
    mcnemar_exact_p: float
    candidate_p95_ms: float
    candidate_cost_per_1k_usd: float
    failed_gates: list[str] = Field(default_factory=list)


class JudgeCalibrationResult(BaseModel):
    judge_name: str
    n_items: int
    raw_agreement: float
    cohens_kappa: float
    leniency_bias_pp: float  # positive = judge over-passes relative to human ground truth
    calibrated_pass: bool
    reason: str


class ModelEconomicsSpec(BaseModel):
    name: str
    quality_pass_rate: float
    p95_latency_ms: float
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    fixed_monthly_hosting_usd: float = 0.0
    one_time_finetune_usd: float = 0.0
    amortize_months: int = 12


class VolumeComparisonRow(BaseModel):
    monthly_requests: int
    cheapest_option: str
    monthly_costs_usd: dict[str, float]


def exact_mcnemar_p(baseline_pass: list[bool], candidate_pass: list[bool]) -> float:
    """Two-sided exact binomial McNemar p-value over discordant pairs (b=pass->fail, c=fail->pass)."""
    b = sum(1 for x, y in zip(baseline_pass, candidate_pass, strict=True) if x and not y)
    c = sum(1 for x, y in zip(baseline_pass, candidate_pass, strict=True) if not x and y)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial tail
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def bootstrap_delta_ci95(
    baseline_pass: list[bool],
    candidate_pass: list[bool],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired bootstrap 95% confidence interval for (candidate - baseline) pass rate in percentage points."""
    rng = random.Random(seed)
    n = len(baseline_pass)
    diffs = [(1.0 if c else 0.0) - (1.0 if b else 0.0) for b, c in zip(baseline_pass, candidate_pass, strict=True)]
    samples: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n * 100.0
        samples.append(s)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    return (round(lo, 2), round(hi, 2))


def evaluate_release_gate(
    baseline: list[EvalSample],
    candidate: list[EvalSample],
    policy: GatePolicy | None = None,
) -> GateCheckResult:
    """Evaluate hard and soft release gates before promoting a prompt or fine-tuned model."""
    policy = policy or GatePolicy()
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Baseline and candidate must be non-empty paired sample lists of equal length.")

    b_pass = [s.passed for s in baseline]
    c_pass = [s.passed for s in candidate]
    n = len(candidate)

    b_rate = sum(b_pass) / n
    c_rate = sum(c_pass) / n
    delta_pp = round((c_rate - b_rate) * 100.0, 2)
    ci95 = bootstrap_delta_ci95(b_pass, c_pass)
    p_val = exact_mcnemar_p(b_pass, c_pass)

    lats = sorted(s.latency_ms for s in candidate)
    p95_ms = round(lats[min(n - 1, int(n * 0.95))], 2)
    cost_1k = round((sum(s.cost_usd for s in candidate) / n) * 1000.0, 4)
    crit = sum(1 for s in candidate if s.critical_failure)
    schema_rate = sum(1 for s in candidate if s.schema_valid) / n

    failed: list[str] = []
    if crit > policy.max_critical_failures:
        failed.append(f"HARD_GATE: {crit} critical failure(s) > limit {policy.max_critical_failures}.")
    if schema_rate < policy.min_schema_valid_rate:
        failed.append(f"HARD_GATE: schema validity {schema_rate:.1%} < {policy.min_schema_valid_rate:.1%}.")
    if c_rate < policy.min_pass_rate:
        failed.append(f"QUALITY_GATE: pass rate {c_rate:.1%} < floor {policy.min_pass_rate:.1%}.")
    if delta_pp < -policy.max_regression_pp:
        failed.append(f"REGRESSION_GATE: dropped {delta_pp:+.2f} pp vs baseline (limit -{policy.max_regression_pp:.1f} pp, p={p_val:.4f}).")
    if p95_ms > policy.max_p95_latency_ms:
        failed.append(f"LATENCY_GATE: p95 {p95_ms:.1f} ms > ceiling {policy.max_p95_latency_ms:.1f} ms.")
    if cost_1k > policy.max_cost_per_1k_usd:
        failed.append(f"COST_GATE: ${cost_1k:.2f}/1k runs > budget ${policy.max_cost_per_1k_usd:.2f}/1k.")

    return GateCheckResult(
        approved=len(failed) == 0,
        baseline_pass_rate=round(b_rate, 4),
        candidate_pass_rate=round(c_rate, 4),
        delta_pp=delta_pp,
        bootstrap_ci95_pp=ci95,
        mcnemar_exact_p=p_val,
        candidate_p95_ms=p95_ms,
        candidate_cost_per_1k_usd=cost_1k,
        failed_gates=failed,
    )


def audit_judge_calibration(
    judge_name: str,
    human_labels: list[bool],
    judge_labels: list[bool],
    min_kappa: float = 0.75,
    max_abs_bias_pp: float = 5.0,
) -> JudgeCalibrationResult:
    """Measure Cohen's kappa and leniency bias between an automated judge and human gold labels."""
    n = len(human_labels)
    if n == 0 or n != len(judge_labels):
        raise ValueError("human_labels and judge_labels must be non-empty and equal length.")

    agree = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h == j)
    po = agree / n
    ph_yes = sum(human_labels) / n
    pj_yes = sum(judge_labels) / n
    pe = ph_yes * pj_yes + (1.0 - ph_yes) * (1.0 - pj_yes)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    bias_pp = round((pj_yes - ph_yes) * 100.0, 2)

    ok = kappa >= min_kappa and abs(bias_pp) <= max_abs_bias_pp
    reason = (
        f"Calibrated (kappa={kappa:.3f} >= {min_kappa}, bias={bias_pp:+.1f} pp)."
        if ok
        else f"REJECTED judge: kappa={kappa:.3f} (need >= {min_kappa}) or leniency bias={bias_pp:+.1f} pp (limit +/-{max_abs_bias_pp:.1f} pp)."
    )
    return JudgeCalibrationResult(
        judge_name=judge_name,
        n_items=n,
        raw_agreement=round(po, 4),
        cohens_kappa=round(kappa, 4),
        leniency_bias_pp=bias_pp,
        calibrated_pass=ok,
        reason=reason,
    )


def monthly_cost_usd(
    spec: ModelEconomicsSpec,
    monthly_requests: int,
    avg_input_tokens: int = 1200,
    avg_output_tokens: int = 350,
) -> float:
    var_cost = monthly_requests * (
        (avg_input_tokens / 1_000_000.0) * spec.input_cost_per_1m_usd
        + (avg_output_tokens / 1_000_000.0) * spec.output_cost_per_1m_usd
    )
    amortized = spec.one_time_finetune_usd / max(1, spec.amortize_months)
    return round(var_cost + spec.fixed_monthly_hosting_usd + amortized, 2)


def compute_breakeven_table(
    options: list[ModelEconomicsSpec],
    volumes: list[int] | None = None,
    avg_input_tokens: int = 1200,
    avg_output_tokens: int = 350,
) -> list[VolumeComparisonRow]:
    volumes = volumes or [10_000, 50_000, 250_000, 1_000_000, 5_000_000]
    rows: list[VolumeComparisonRow] = []
    for v in volumes:
        costs = {
            opt.name: monthly_cost_usd(opt, v, avg_input_tokens=avg_input_tokens, avg_output_tokens=avg_output_tokens)
            for opt in options
        }
        cheapest = min(costs, key=lambda k: costs[k])
        rows.append(VolumeComparisonRow(monthly_requests=v, cheapest_option=cheapest, monthly_costs_usd=costs))
    return rows


def summarize_median_latency(samples: list[EvalSample]) -> float:
    return round(median(s.latency_ms for s in samples), 2)
