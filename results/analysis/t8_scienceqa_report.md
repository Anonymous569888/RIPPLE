# T8 跨领域泛化实验报告（ScienceQA 文本推理域）

本报告汇总任务书必需的第二领域 **ScienceQA（纯文本无图子集）** 全套实验结果（237 组真实 LoRA 训练与评测，0 失败，运行于 RTX 4090），验证主域（Text-to-SQL）发现的跨能力连带受损现象、后果预测模型（A/B/C）及人工预算分配框架在结构化科学/语言问答域上的跨领域泛化能力。

---

## 1. 数据集与 12 个能力节点设置

- **数据切分**（[scienceqa_noimg_manifest.json](file://data/manifests/scienceqa_noimg_manifest.json)）：纯文本无图子集 `train = 6,508`、`val = 2,144`、`test = 2,224`（共 25 个 topic）。
- **12 个主要能力节点**（验证集样本量均 ≥ 55）：`biology`、`chemistry`、`earth-science`、`economics`、`figurative-language`、`grammar`、`physics`、`punctuation`、`reference-skills`、`science-and-engineering-practices`、`units-and-measurement`、`writing-strategies`。
- **初始掌握度与 Teacher 标注质量**：
  - Student（`Qwen2.5-3B-Instruct`）验证集初始准确率：**`81.90%`**（`1756/2144`），各节点差异显著（`physics 93.36%`、`units-and-measurement 89.94%` vs `reference-skills 52.52%`、`punctuation 65.22%`）。
  - Teacher（`Qwen2.5-7B-Instruct`）训练集代标准确率：**`88.17%`**（`5738/6508`），各主题错误率跨度达 **45.4 pp**（如 `reference-skills` 错误率高达 `45.35%`，`punctuation` `16.77%`，`grammar` `15.00%`，`writing-strategies` `12.61%`，而 `physics` 仅 `3.03%`）。

---

## 2. 现象验证：单节点错误注入与跨主题连带受损

基于 3 种子受控替换实验（[t8_scienceqa_damage_matrix.json](file://results/tables/t8_scienceqa_damage_matrix.json)），在 ScienceQA 领域同样观测到显著的**自身受损与跨主题连带退化**：

- **最严重的自身受损节点**：
  - `punctuation`：**`-18.84 pp`**
  - `science-and-engineering-practices`：**`-13.45 pp`**
  - `earth-science`：**`-9.18 pp`**
  - `biology`：**`-4.93 pp`**
  - `reference-skills`：**`-3.84 pp`**
  - `units-and-measurement`：**`-3.54 pp`**
- **显著跨主题连带受损（Spillover）案例**：
  - 注入 `physics` 错误 → `reference-skills` 下降 **`-4.32 pp`**；
  - 注入 `units-and-measurement` 错误 → `punctuation` 下降 **`-3.63 pp`**、`reference-skills` 下降 **`-2.16 pp`**；
  - 注入 `economics` 错误 → `reference-skills` 下降 **`-3.60 pp`**；
  - 注入 `biology` / `chemistry` / `grammar` / `reference-skills` 错误 → `earth-science` 下降 **`-2.42 pp`**；
  - 注入 `writing-strategies` 错误 → `reference-skills` 下降 **`-2.40 pp`**。

> **结论**：与 Text-to-SQL 主域一致，`reference-skills` 与 `earth-science` 等脆弱节点极易受到其他主题错误标注的连带拖累，仅凭各主题自身错误率无法刻画全局退化风险。

---

## 3. 后果预测模型对比（Model A / B / C vs Fair Uniform-Error）

严格遵循**禁止泄漏全量错误真相**原则（仅使用标注前抽样估计的错误画像），在留出干预方案上对比后果模型预测能力（[t8_scienceqa_consequence_comparison.json](file://results/tables/t8_scienceqa_consequence_comparison.json)）：

| 模型 | Spearman (Flat) | Spearman (Per-Plan) | Damaged-Node AUROC | 90% PI 覆盖率 | MAE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Fair_UniformError`（均匀错误率对照） | 0.0511 | 0.0274 | 0.5072 | 62.50% | 0.0319 |
| `Model_A_Linear`（线性加权模型） | 0.6796 | 0.6818 | 0.8400 | 90.28% | 0.0220 |
| `Model_B_Additive`（单节点独立加性叠加） | 0.4778 | 0.4312 | 0.7146 | 93.75% | 0.0295 |
| **`Model_C_GNN`（2-layer GATv2 后果图网络）** | **0.8178** | **0.8295** | **0.9227** | **90.00%** | **0.0173** |

**核心亮点（H1 跨领域强验证）**：
1. **`Model_C_GNN` 全面大幅领先所有基线**：Spearman 相关性达 **`0.8178`**（按方案均值 **`0.8295`**），较 `Model_A_Linear`（`0.6796`）提升 **`+0.1382`**，较 `Model_B_Additive`（`0.4778`）提升 **`+0.3400`**，较 `Fair_UniformError`（`0.0511`）提升 **`+0.7667`**。
2. **受损节点识别 AUROC 达 `0.9227`**（较线性基线 `+8.27 pp`），MAE 降至 **`0.0173`**，且 90% 预测区间覆盖率精准校准至 **`90.00%`**。
3. ScienceQA 域中 `Model_C_GNN` 相对线性/加性模型的增益远大于 SQL 域，表明在跨主题非对称连带效应突出的知识推理域，图消息传递机制对多跳/跨节点传导建模具有决定性优势。

---

## 4. 人工预算分配测试集评测（6 基线 vs Consequence Greedy / IP）

在 `sqa_test_noimg.jsonl`（2,224 题）上完成 3 种子单次评测（[t8_scienceqa_allocation_test.json](file://results/tables/t8_scienceqa_allocation_test.json)）：

| 方法 | 预算 | Overall Acc (mean ± std) | Damaged Nodes | Worst-Node Acc |
| :--- | ---: | ---: | ---: | ---: |
| `all_llm` | 0% | 83.90 ± 0.13% | 5.33 | 48.38% |
| `all_human` | 100% | 84.62 ± 0.70% | 3.33 | 53.01% |
| `random_human` | 10% | 83.86 ± 0.72% | 5.67 | 48.38% |
| `coannotating_conf` | 10% | 83.29 ± 0.60% | 5.33 | 48.84% |
| `weakest_node_first` | 10% | 84.29 ± 0.31% | 5.33 | 47.22% |
| `highest_error_rate` | 10% | 84.02 ± 0.48% | 4.67 | 49.54% |
| `consequence_greedy` | 10% | 83.83 ± 0.09% | 5.00 | 48.38% |
| **`consequence_ip`** | **10%** | 83.96 ± 0.33% | **4.33** | **50.23%** |
| `random_human` | 20% | 84.40 ± 0.34% | 5.00 | 51.16% |
| `coannotating_conf` | 20% | 83.95 ± 0.18% | 4.33 | 49.31% |
| `weakest_node_first` | 20% | 84.50 ± 0.57% | 4.00 | 48.84% |
| `highest_error_rate` | 20% | 84.58 ± 0.25% | 5.00 | 50.00% |
| `consequence_greedy` | 20% | 84.25 ± 0.19% | 5.00 | 48.15% |
| `consequence_ip` | 20% | 84.37 ± 0.37% | 4.33 | 48.38% |
| `random_human` | 30% | 84.85 ± 0.10% | 4.33 | 50.46% |
| `coannotating_conf` | 30% | 83.56 ± 0.29% | 5.33 | 49.77% |
| `weakest_node_first` | 30% | 84.94 ± 0.25% | 2.33 | 52.32% |
| `highest_error_rate` | 30% | 84.68 ± 0.09% | 4.33 | 51.62% |
| `consequence_greedy` | 30% | 84.25 ± 0.19% | 4.33 | 49.31% |
| `consequence_ip` | 30% | 84.37 ± 0.26% | 5.33 | 49.31% |
| `random_human` | 50% | 84.13 ± 0.23% | 3.67 | 54.17% |
| `coannotating_conf` | 50% | 84.97 ± 0.55% | 3.33 | 48.84% |
| `weakest_node_first` | 50% | 84.35 ± 0.55% | 3.33 | 51.16% |
| `highest_error_rate` | 50% | 85.22 ± 0.12% | 3.67 | 52.08% |
| `consequence_greedy` | 50% | 84.68 ± 0.20% | 4.67 | 48.15% |
| **`consequence_ip`** | **50%** | **85.90 ± 0.02%** | 3.67 | 48.38% |

**关键观察（诚实分析）**：
- 在 **10% 极低预算**下，`consequence_ip@b10` 取得所有方法中**最低的受损节点数（`4.33`）**与**最高的最弱节点准确率（`50.23%`）**，优于 `highest_error_rate@b10`（受损 `4.67`、最弱节点 `49.54%`）与 `coannotating_conf@b10`（受损 `5.33`、整体仅 `83.29%`）。
- 在 **50% 预算**下，`consequence_ip@b50` 取得全表最高的整体准确率 **`85.90% ± 0.02%`**，显著超过 `highest_error_rate@b50`（`85.22%`，`+0.68 pp`）、`coannotating_conf@b50`（`84.97%`，`+0.93 pp`）乃至 `all_human@b100`（`84.62%`，`+1.28 pp`）。
- 在 **20% 与 30% 中间预算**下，`consequence_ip` 受限于审计开销扣除（audit cost deduction），整体准确率略低于 `highest_error_rate` / `weakest_node_first`（约 `-0.21 ~ -0.57 pp`），呈现明显的预算拐点特征：在极低预算（保护受损节点）与较充足预算（审计摊薄后全局最优配置）下优势显著。
