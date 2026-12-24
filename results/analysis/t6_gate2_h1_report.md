# T6 后果模型对比与 H1 / 闸门二（Gate 2）判定记录

> 使用抽样错误画像 `m=25`（零全量真相泄漏校验通过），在 `58` 份严格留出计划（30 未见能力组合 + 30 未见预算档位）上评测。

| 模型版本 | Spearman (Flat) | Spearman (Per-Plan) | Damaged-Node AUROC | 90% PI Coverage | MAE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Baseline_UniformError` | 0.7822 | 0.7993 | 0.9124 | 0.9195 | 0.0147 |
| `Model_A_Linear` | 0.7822 | 0.7993 | 0.9124 | 0.9195 | 0.0147 |
| `Model_B_Additive_V1_Structural` | 0.7215 | 0.7384 | 0.8404 | 0.9353 | 0.0164 |
| `Model_B_Additive_V2_SkillIt` | 0.7136 | 0.7368 | 0.8423 | 0.9368 | 0.0165 |
| `Model_C_GNN_V1_Structural` | 0.7808 | 0.7999 | 0.9165 | 0.9170 | 0.0149 |
| `Model_C_GNN_V2_SkillIt` | 0.7845 | 0.8038 | 0.9118 | 0.9190 | 0.0148 |
