# RIPPLE: Forecasting Cross-Capability Spillover from LLM Labeling Errors and Diagnosing Pre-Annotation Budget Allocation

> Anonymous code, trained forecaster checkpoints, and experimental artifacts for the ACL submission **"RIPPLE: Forecasting Cross-Capability Spillover from LLM Labeling Errors and Diagnosing Pre-Annotation Budget Allocation"**.

![RIPPLE Overview](results/figures/pub/fig_ripple_framework.png)

## Overview

With a fixed human verification budget, practitioners must decide which LLM-generated training labels to replace with human references *before* fine-tuning a student model. Switching labels for a single capability can trigger **signed cross-capability spillover**—improving one co-tagged capability while harming another.

**RIPPLE** decouples offline consequence learning from online budget allocation:
1. **Stratified Pre-Annotation Audit (`src/teacher/`)**: Samples up to $m$ examples per capability (deduplicated across overlapping tags) to estimate capability-level teacher error rates $\hat{e}_v$ and error-type profiles with zero full-truth leakage.
2. **Signed Residual GATv2 Forecaster (`src/consequence/`)**: Predicts per-capability accuracy shift means and calibrated uncertainty $(\mu_v(P), \hat{\sigma}_v(P))$ jointly across capabilities, with optional within-capability correlation regularization ($\mathcal{L}_{\text{corr}}$) and empirical residual calibration.
3. **Risk-Aware Budget Allocators (`src/allocation/`)**: **RIPPLE-Greedy** (marginal utility per newly verified item with joint rescoring) and **RIPPLE-IP** (integer linear program over union-charged capability switches) balance expected gains against downside regression risk.

## Main Experimental Results

### 1. Held-Out Consequence Forecasting ($m = 25$, Table 2)

| Forecaster | SQL $\rho_{\text{flat}} \uparrow$ | SQL $\rho_{\text{node}} \uparrow$ | SQL AUC $\uparrow$ | SQL MAE (pp) $\downarrow$ | ScienceQA $\rho_{\text{flat}} \uparrow$ | ScienceQA AUC $\uparrow$ | ScienceQA MAE (pp) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform error | 0.340 | −0.079 | 0.632 | 2.32 | 0.051 | 0.507 | 3.19 |
| Plan-invariant | 0.700 | — | 0.827 | 1.68 | 0.452 | 0.696 | 2.95 |
| Additive ($G_{\text{syn}}$) | 0.712 | 0.110 | 0.836 | 1.66 | 0.478 | 0.715 | 2.95 |
| Linear Ridge | 0.770 | 0.128 | 0.908 | 1.49 | 0.680 | 0.840 | 2.20 |
| RIPPLE ($G_{\text{syn}}$) | 0.768 | 0.129 | 0.910 | 1.52 | **0.818** | **0.923** | **1.73** |
| RIPPLE ($G_{\text{emp}}$) | 0.772 | 0.133 | 0.905 | 1.52 | — | — | — |
| **RIPPLE + $\mathcal{L}_{\text{corr}}$** | **0.781** | **0.272** | **0.925** | **1.45** | 0.812 | 0.918 | 1.78 |

### 2. Budgeted Allocation Outcomes (Tables 3 & 4)

- **Locked Text-to-SQL Test Set (Spider + BIRD, 1,282 queries, 5 seeds)**:
  - **RIPPLE-Greedy @ 20% budget**: **46.57%** EX (highest overall), **0.20** strictly damaged capabilities (0.00 under $>1$ pp threshold), 14.43% worst-capability EX.
  - **RIPPLE-Greedy @ 50% budget**: **0.00** damaged capabilities across all 5 seeds, 13.11% worst-capability EX, 34.56% macro EX.
  - **RIPPLE-IP @ 20% budget**: **16.06%** worst-capability EX (highest across all policies and budgets).
- **ScienceQA Test Set (Text-only, 2,224 items, 3 seeds)**:
  - **RIPPLE-IP @ 50% budget**: **85.90%** accuracy (surpassing All Human 84.62% and Highest Error Rate 85.22%).
  - **RIPPLE-Greedy @ 10% budget**: **1.33** damaged topics (lowest damage at 10% budget).

## Repository Contents

```text
RIPPLE/
├── src/
│   ├── capability/       # SQL AST capability parser (sqlglot) & SQL execution engine
│   ├── teacher/          # Pre-annotation m-sampled teacher error profiler
│   ├── student/          # LoRA fine-tuning & vLLM batch evaluation
│   ├── consequence/      # Signed Residual GATv2 forecaster & baselines (Linear, Additive)
│   └── allocation/       # RIPPLE-Greedy, RIPPLE-IP (PuLP/CBC), and routing baselines
├── checkpoints/
│   └── consequence_gnn/  # Trained Signed Residual GATv2 weights (G_syn & G_emp)
├── data/
│   ├── manifests/        # Frozen split manifests (Spider+BIRD & ScienceQA)
│   └── processed/        # Capability graphs (G_syn, G_emp) & processed JSONL splits
├── experiments/
│   ├── teacher/          # Full-pool Qwen2.5-7B-Instruct SQL predictions & error profiles
│   ├── t4_phenomenon/    # Seed-level SQL source-replacement evaluation summaries (101 runs)
│   ├── interventions/    # Offline intervention plan index & 898 seed-level eval summaries
│   ├── allocation/       # SQL val (130 runs) & locked test (131 runs) allocation summaries
│   ├── m1_init_mastery_qwen25_3b_val/  # Initial SQL student mastery summary
│   ├── scienceqa/        # ScienceQA init, teacher, phenomenon, intervention & test summaries
│   └── cross_student/    # Phi-3.5-mini cross-family transfer & allocation eval summaries
├── results/
│   ├── tables/           # Complete JSON result tables (main & supplementary experiments)
│   ├── figures/pub/      # Publication figures (vector PDF & 300 DPI PNG)
│   └── analysis/         # Gate-by-gate & supplementary diagnostic reports
├── scripts/              # End-to-end experiment, diagnostic, and plotting scripts
├── tests/                # Unit tests for parser, forecaster, and allocators
├── confirmed_experiment_protocol.json
├── requirements.txt
└── REPRODUCE.md
```

## Quick Start & Fast Reproduction (No LLM Fine-Tuning Required)

All seed-level student evaluation summaries (`summary.json`) are archived under `experiments/`, allowing reviewers to reproduce the forecasting models, correlation-loss sweeps, allocation tables, and figures on CPU or a single GPU in minutes:

```bash
pip install -r requirements.txt

# 1. Verify SQL parser, Signed Residual GATv2, and RIPPLE-Greedy / RIPPLE-IP allocators
python -m unittest discover -s tests -v

# 2. Re-train & evaluate forecasters on the 60 held-out SQL plans (Table 2, 5 GNN seeds)
python scripts/eval_t6_unified_60plans.py

# 3. Reproduce the within-capability correlation loss sweep (Table 11 & Fig. 6a-b)
python scripts/run_supp3b_corr_sweep.py

# 4. Re-aggregate locked SQL test allocation outcomes from seed-level summaries (Table 3)
python scripts/analyze_t7_allocation.py --eval_split test --init_summary experiments/allocation/test/evals/student_init_test/summary.json

# 5. Regenerate diagnostic & publication figures
python scripts/generate_strong_accept_figures.py
```

See [REPRODUCE.md](REPRODUCE.md) for full end-to-end LoRA fine-tuning and evaluation commands across all stages (M1–M5, ScienceQA, and Phi-3.5-mini transfer).
