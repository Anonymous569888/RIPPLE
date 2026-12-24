# Reproduction Guide

All experiments were executed on an 8×RTX 4090 (48GB) server using open-weight models (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, and `microsoft/Phi-3.5-mini-instruct`) and public benchmarks (Spider, BIRD, and ScienceQA).

## 1. Environment & Frozen Protocol

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Optional environment variables for separate training and vLLM inference Python interpreters:
   ```bash
   export TRAIN_PYTHON=$(which python)
   export VLLM_PYTHON=$(which python)
   ```
3. Frozen study protocol: `confirmed_experiment_protocol.json`
4. Frozen data split manifests:
   - Text-to-SQL: `data/manifests/m1_frozen_splits_manifest.json` (`sql_pool=17,168` / `sql_val=1,283` / `sql_test=1,282`)
   - ScienceQA (text-only): `data/manifests/scienceqa_noimg_manifest.json` (`train=6,508` / `val=2,144` / `test=2,224`)
5. Run unit tests to verify core modules (`sqlglot` capability parser, Signed Residual GATv2 forecaster, and `RIPPLE-Greedy` / `RIPPLE-IP` allocators):
   ```bash
   python -m unittest discover -s tests -v
   ```

## 2. Stage-by-Stage Reproduction

### Stage 1: Dataset Audit & Capability Graphs
```bash
python scripts/audit_datasets.py
```

### Stage 2: Source-Replacement Spillover Study (§5.1)
```bash
python scripts/run_t4_phenomenon.py --gpus 0 1
python scripts/analyze_t4_and_build_skillit.py
```
Outputs: `results/tables/t4_damage_matrix.json`, `data/processed/sql_capability_graph_v2_skillit.json`.

### Stage 3: Offline Intervention Bank & Consequence Forecaster (§5.2)
```bash
python scripts/run_t5_interventions.py --gpus 0 1 2 3
python scripts/run_t6_consequence_models.py
python scripts/eval_t6_unified_60plans.py
python scripts/eval_h1_significance.py
```
Outputs: `checkpoints/consequence_gnn/model_c_V1_Structural_best.pt`, `checkpoints/consequence_gnn/model_c_V2_SkillIt_best.pt`, `results/tables/t6_consequence_comparison_60plans.json`, `results/tables/h1_significance_tests.json`.

### Stage 4: Risk-Aware Budget Allocation on SQL (§5.3)
```bash
# Validation-set sweep across budgets and seeds
python scripts/run_t7_allocation.py --gpus 0 1 2 --budget_tiers 0.10 0.20 0.30 0.50 --seeds 42 43 44 45 46 --pool_size 800 --m_tier 25 --eval_split val
python scripts/analyze_t7_allocation.py --eval_split val

# Single-shot locked test-set evaluation
python scripts/run_t7_single_shot_test_eval.py --gpus 0 1 2 --confirm_single_test_run
python scripts/analyze_t7_allocation.py --eval_split test
```
Outputs: `results/tables/t7_allocation_val.json`, `results/tables/t7_allocation_test.json`.

### Stage 5: Cross-Domain ScienceQA Experiments (§5.1–§5.3)
```bash
python scripts/run_t8_scienceqa_full.py --gpus 0 1
python scripts/eval_sqa_init_test_samesplit.py
```
Outputs: `results/tables/t8_scienceqa_damage_matrix.json`, `results/tables/t8_scienceqa_consequence_comparison.json`, `results/tables/t8_scienceqa_allocation_test_samesplit.json`.

### Stage 6: Diagnostics, $\mathcal{L}_{\text{corr}}$ Sweep, Tagger Robustness & Phi-3.5-mini Transfer (§6)
```bash
python scripts/run_supp1_ablations_and_sample_curve.py
python scripts/run_supp2_cross_student_transfer.py
python scripts/run_supp3_within_node_ranking.py
python scripts/run_supp3b_corr_sweep.py
python scripts/run_supp4_phi_recal_alloc.py
python scripts/run_supp5_unlabeled_tagger.py
```

### Stage 7: Publication Figures
```bash
python scripts/generate_publication_figures.py
python scripts/generate_supp_figures.py
python scripts/generate_strong_accept_figures.py
```
