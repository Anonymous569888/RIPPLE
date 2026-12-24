# T7 人工预算分配与 6 基线对比报告（`VAL`）

| 方法 | 预算 | Overall EX (mean±std) | Damaged Nodes | Worst-Node EX |
| :--- | ---: | ---: | ---: | ---: |
| `all_human` | 100% | 46.30 ± 0.38% | 1.00 ± 0.00 | 17.74% |
| `all_llm` | 0% | 45.04 ± 0.47% | 1.60 ± 0.80 | 10.00% |
| `coannotating_conf` | 10% | 45.61 ± 0.65% | 1.00 ± 0.63 | 10.65% |
| `coannotating_conf` | 20% | 45.42 ± 0.11% | 1.00 ± 0.63 | 10.97% |
| `coannotating_conf` | 30% | 45.94 ± 0.31% | 0.20 ± 0.40 | 12.58% |
| `coannotating_conf` | 50% | 45.97 ± 0.37% | 0.60 ± 0.49 | 16.36% |
| `consequence_greedy` | 10% | 45.53 ± 0.50% | 0.40 ± 0.49 | 12.26% |
| `consequence_greedy` | 20% | 45.85 ± 0.60% | 0.60 ± 0.49 | 11.29% |
| `consequence_greedy` | 30% | 46.08 ± 0.57% | 0.00 ± 0.00 | 12.90% |
| `consequence_greedy` | 50% | 45.96 ± 0.61% | 0.00 ± 0.00 | 15.25% |
| `consequence_ip` | 10% | 45.46 ± 0.57% | 0.20 ± 0.40 | 13.22% |
| `consequence_ip` | 20% | 45.52 ± 0.80% | 0.80 ± 0.75 | 12.72% |
| `consequence_ip` | 30% | 45.30 ± 0.40% | 0.00 ± 0.00 | 16.07% |
| `consequence_ip` | 50% | 45.05 ± 0.20% | 0.60 ± 0.49 | 14.63% |
| `highest_error_rate` | 10% | 45.36 ± 0.46% | 0.40 ± 0.49 | 12.94% |
| `highest_error_rate` | 20% | 45.21 ± 0.15% | 0.00 ± 0.00 | 14.38% |
| `highest_error_rate` | 30% | 45.53 ± 0.45% | 0.20 ± 0.40 | 15.83% |
| `highest_error_rate` | 50% | 45.60 ± 0.49% | 0.00 ± 0.00 | 16.66% |
| `random_human` | 10% | 45.81 ± 0.35% | 1.20 ± 0.40 | 9.68% |
| `random_human` | 20% | 45.75 ± 0.61% | 0.80 ± 0.40 | 11.29% |
| `random_human` | 30% | 46.08 ± 0.90% | 1.20 ± 0.75 | 11.94% |
| `random_human` | 50% | 45.97 ± 0.49% | 0.80 ± 0.40 | 13.57% |
| `weakest_node_first` | 10% | 44.95 ± 0.24% | 0.60 ± 0.49 | 11.61% |
| `weakest_node_first` | 20% | 45.85 ± 0.28% | 0.20 ± 0.40 | 15.39% |
| `weakest_node_first` | 30% | 45.67 ± 0.33% | 0.00 ± 0.00 | 15.31% |
| `weakest_node_first` | 50% | 46.13 ± 0.51% | 0.00 ± 0.00 | 15.11% |

## 重点对照：本方法（Consequence Greedy / IP）vs 按错误率分配（Highest Error Rate）

```json
{
  "consequence_greedy_vs_highest_error_rate@b10": {
    "delta_overall_ex": 0.0017,
    "p_overall_ex": 0.6272,
    "d_overall_ex": 0.2349,
    "delta_damaged_nodes": 0.0,
    "p_damaged_nodes": 1.0,
    "d_damaged_nodes": 0.0,
    "delta_worst_node_ex": -0.0068
  },
  "consequence_ip_vs_highest_error_rate@b10": {
    "delta_overall_ex": 0.001,
    "p_overall_ex": 0.5356,
    "d_overall_ex": 0.3027,
    "delta_damaged_nodes": -0.2,
    "p_damaged_nodes": 0.3739,
    "d_damaged_nodes": -0.4472,
    "delta_worst_node_ex": 0.0028
  },
  "consequence_greedy_vs_highest_error_rate@b20": {
    "delta_overall_ex": 0.0064,
    "p_overall_ex": 0.082,
    "d_overall_ex": 1.0331,
    "delta_damaged_nodes": 0.6,
    "p_damaged_nodes": 0.0705,
    "d_damaged_nodes": 1.0954,
    "delta_worst_node_ex": -0.0309
  },
  "consequence_ip_vs_highest_error_rate@b20": {
    "delta_overall_ex": 0.0031,
    "p_overall_ex": 0.4677,
    "d_overall_ex": 0.3584,
    "delta_damaged_nodes": 0.8,
    "p_damaged_nodes": 0.0993,
    "d_damaged_nodes": 0.9562,
    "delta_worst_node_ex": -0.0166
  },
  "consequence_greedy_vs_highest_error_rate@b30": {
    "delta_overall_ex": 0.0055,
    "p_overall_ex": 0.0259,
    "d_overall_ex": 1.5451,
    "delta_damaged_nodes": -0.2,
    "p_damaged_nodes": 0.3739,
    "d_damaged_nodes": -0.4472,
    "delta_worst_node_ex": -0.0293
  },
  "consequence_ip_vs_highest_error_rate@b30": {
    "delta_overall_ex": -0.0023,
    "p_overall_ex": 0.2136,
    "d_overall_ex": -0.6608,
    "delta_damaged_nodes": -0.2,
    "p_damaged_nodes": 0.3739,
    "d_damaged_nodes": -0.4472,
    "delta_worst_node_ex": 0.0023
  },
  "consequence_greedy_vs_highest_error_rate@b50": {
    "delta_overall_ex": 0.0036,
    "p_overall_ex": 0.1737,
    "d_overall_ex": 0.7393,
    "delta_damaged_nodes": 0.0,
    "p_damaged_nodes": 1.0,
    "d_damaged_nodes": 0.0,
    "delta_worst_node_ex": -0.0141
  },
  "consequence_ip_vs_highest_error_rate@b50": {
    "delta_overall_ex": -0.0055,
    "p_overall_ex": 0.0421,
    "d_overall_ex": -1.3181,
    "delta_damaged_nodes": 0.6,
    "p_damaged_nodes": 0.0705,
    "d_damaged_nodes": 1.0954,
    "delta_worst_node_ex": -0.0204
  }
}
```
