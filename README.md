# llm-eval-gate — Consulting Release Gates, Judge Calibration & Build-vs-Buy Economics

Part of **Automate My Old Jobs — Stop 7 (AI/ML Consulting, Possible Futures, LLC)**, pairing with [`LLM_tuning_demonstration`](https://github.com/5x5x5x5/LLM_tuning_demonstration) (GPU QLoRA/DPO training pipeline, awaiting a cloud GPU benchmark run) and [`grpo-countdown-modal`](https://github.com/5x5x5x5/grpo-countdown-modal) (verifiable-reward RL on Modal GPUs).

## Why This Exists (The Consulting Reality)

Before a client spends weeks fine-tuning a model, three engineering questions decide whether an AI project succeeds or wastes budget:
1. **Can we trust our automated evaluator?** An uncalibrated LLM-as-judge that rubber-stamps 60% of failures creates eval theater.
2. **Will CI catch regressions before production?** A candidate model that is cheaper and faster can still introduce silent schema breaks or critical safety regressions.
3. **At what request volume does fine-tuning actually beat an API?** Below ~900k requests/month, a mid-tier API with RAG usually beats a dedicated fine-tuned GPU node on total cost of ownership.

## What Is Automated vs. What Stays Human

| Automated by `llm-eval-gate` | Stays Human (Principal Consultant / Client Lead) |
|---|---|
| Paired bootstrap 95% CIs and exact binomial McNemar significance tests | Defining business error-cost asymmetry and hard-gate thresholds |
| Judge calibration audit (Cohen's $\kappa$ + leniency bias vs. human gold set) | Labeling the initial human gold set and reviewing disagreements |
| Hard/soft CI release gates (critical failures, JSON schema rate, p95 latency, $/1k budget) | Data-residency, compliance (HIPAA/GxP), and vendor lock-in judgment |
| Monthly-volume TCO break-even modeling (API vs. amortized fine-tune + GPU hosting) | Go/no-go investment call with the client |

## Measured Demo Results (`evals/consulting_demo_results.json`)

- **Judge calibration (40 human-labeled items):**
  - Uncalibrated lenient judge: $\kappa = 0.500$, leniency bias `+15.0 pp` → **REJECTED**
  - Rubric-calibrated judge: $\kappa = 0.867$, leniency bias `0.0 pp` → **APPROVED**
- **Paired release gate (60-item domain test set):**
  - Improved candidate (`93.3%` vs. `83.3%` baseline, `+10.0 pp`, exact McNemar $p = 0.0312$, p95 `390 ms`, `$1.40/1k`) → **APPROVED**
  - Cheaper regressed candidate (`78.3%`, 2 critical failures, 1 schema break) → **BLOCKED** (`HARD_GATE`, `QUALITY_GATE`, `REGRESSION_GATE`)
- **Build-vs-Buy Crossover (1,200 in / 350 out tokens per request):**
  - At **10k–250k req/mo:** `midtier_api_rag` wins (`$10.40`–`$260/mo`) vs. `$950/mo` amortized self-hosted 8B fine-tune.
  - At **1M–5M req/mo:** `finetuned_8b_selfhosted` wins (`$950/mo` fixed vs. `$1,040`–`$5,200/mo` mid-tier API and `$8,850`–`$44,250/mo` frontier API).

## Where It Fails (Honest Limits)

1. **Statistical power on tiny eval sets:** With <30 items, exact McNemar and bootstrap CIs are wide—small real improvements won't clear significance.
2. **Static pricing assumptions:** GPU utilization, autoscaling-to-zero latency, and API price cuts shift the break-even curve; inputs must be updated per engagement.
3. **Training proof lives on GPUs:** This repo intentionally runs 100% locally on CPU to prove the *decision, calibration, and gating layer*; the paired GPU training numbers live in `grpo-countdown-modal` and the upcoming cloud GPU run of `LLM_tuning_demonstration`.

## Build Time

- **Hours to build (v0.1):** ~0.8 hours.

## Quickstart

```bash
uv sync --extra dev
uv run llm-eval-gate evals/consulting_demo_results.json
uv run pytest -v
uv run ruff check src tests
```
