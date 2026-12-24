# T4 现象实验分析与闸门一（Gate 1）判定记录

> 所有指标由 `scripts/analyze_t4_and_build_skillit.py` 从 5 种子真实运行日志生成。

## 1. 三类损伤来源量级对比
```json
{
  "init_overall_node_mean": 0.2744,
  "all_gold_overall_node_mean": 0.3398,
  "clean_single_node_forgetting_neg_transfer": {
    "num_negative_off_diag_pairs": 68,
    "mean_drop_when_negative": -0.0414,
    "worst_drop": -0.1382,
    "overall_off_diag_mean": -0.0046
  },
  "wrong_label_controlled_contrast": {
    "mean_self_delta": -0.0233,
    "worst_self_drop": -0.0759,
    "num_self_drops": 10,
    "mean_off_diag_delta": -0.0038,
    "num_negative_off_diag_pairs": 81,
    "mean_off_diag_drop_when_negative": -0.0172,
    "worst_off_diag_drop": -0.0517,
    "num_stat_sig_drops_p05": 33
  }
}
```

## 2. 各节点自身受损（对角线）与连带最重外溢（非对角线）

| 被替换代标的节点 | 自身变化 (pp, mean±std) | 最重连带受损节点 | 连带变化 (pp) |
| :--- | ---: | :--- | ---: |
| `single_table_filter` | +2.02 ± 0.84 | `string_ops` | -5.17 |
| `aggregation` | -0.96 ± 0.84 | `string_ops` | -4.48 |
| `group_by_having` | -1.74 ± 1.01 | `order_limit` | -3.35 |
| `order_limit` | -4.09 ± 1.31 | `conditional_expr` | -3.12 |
| `multi_table_join` | -1.86 ± 1.07 | `distinct` | -3.62 |
| `nested_subquery` | -0.57 ± 3.44 | `conditional_expr` | -3.38 |
| `set_operations` | -2.44 ± 3.09 | `order_limit` | -2.31 |
| `string_ops` | -6.90 ± 2.18 | `order_limit` | -2.53 |
| `date_time_ops` | -4.19 ± 2.62 | `arithmetic_cast` | -3.19 |
| `conditional_expr` | +1.56 ± 2.38 | `distinct` | -1.69 |
| `arithmetic_cast` | -1.18 ± 2.16 | `distinct` | -3.25 |
| `distinct` | -7.59 ± 1.30 | `string_ops` | -3.10 |
