# T7 人工预算分配与 6 基线对比报告（`TEST`）

| 方法 | 预算 | Overall EX (mean±std) | Damaged Nodes | Worst-Node EX |
| :--- | ---: | ---: | ---: | ---: |
| `all_human` | 100% | 45.52 ± 0.14% | 1.40 ± 0.49 | 12.13% |
| `all_llm` | 0% | 45.54 ± 0.51% | 2.20 ± 0.75 | 9.18% |
| `coannotating_conf` | 10% | 45.68 ± 0.57% | 1.00 ± 0.89 | 12.46% |
| `coannotating_conf` | 20% | 46.05 ± 0.25% | 0.60 ± 0.49 | 11.48% |
| `coannotating_conf` | 30% | 46.27 ± 0.46% | 0.60 ± 0.80 | 11.15% |
| `coannotating_conf` | 50% | 46.52 ± 0.45% | 0.40 ± 0.49 | 12.46% |
| `consequence_greedy` | 10% | 45.87 ± 0.58% | 1.20 ± 1.47 | 13.77% |
| `consequence_greedy` | 20% | 46.57 ± 0.73% | 0.20 ± 0.40 | 14.43% |
| `consequence_greedy` | 30% | 46.16 ± 0.96% | 0.60 ± 0.49 | 12.13% |
| `consequence_greedy` | 50% | 45.74 ± 0.40% | 0.00 ± 0.00 | 13.11% |
| `consequence_ip` | 10% | 45.80 ± 0.38% | 1.40 ± 1.02 | 11.80% |
| `consequence_ip` | 20% | 45.80 ± 0.27% | 1.20 ± 0.40 | 16.06% |
| `consequence_ip` | 30% | 45.71 ± 0.39% | 0.60 ± 0.49 | 13.12% |
| `consequence_ip` | 50% | 45.93 ± 0.45% | 1.00 ± 0.89 | 9.84% |
| `highest_error_rate` | 10% | 45.80 ± 0.63% | 0.80 ± 0.75 | 13.12% |
| `highest_error_rate` | 20% | 45.38 ± 0.43% | 0.40 ± 0.49 | 12.46% |
| `highest_error_rate` | 30% | 45.43 ± 0.52% | 0.40 ± 0.49 | 11.15% |
| `highest_error_rate` | 50% | 45.82 ± 0.43% | 0.40 ± 0.49 | 10.50% |
| `random_human` | 10% | 45.79 ± 0.62% | 1.80 ± 0.40 | 9.51% |
| `random_human` | 20% | 46.34 ± 0.45% | 1.60 ± 0.80 | 9.51% |
| `random_human` | 30% | 46.19 ± 0.76% | 1.20 ± 0.75 | 10.49% |
| `random_human` | 50% | 46.40 ± 0.50% | 1.00 ± 0.89 | 10.17% |
| `weakest_node_first` | 10% | 45.46 ± 0.58% | 1.20 ± 1.17 | 10.17% |
| `weakest_node_first` | 20% | 45.77 ± 0.66% | 0.40 ± 0.49 | 15.08% |
| `weakest_node_first` | 30% | 45.59 ± 0.24% | 0.00 ± 0.00 | 12.13% |
| `weakest_node_first` | 50% | 45.63 ± 0.29% | 0.20 ± 0.40 | 11.81% |

## 重点对照：本方法（Consequence Greedy / IP）vs 按错误率分配（Highest Error Rate）

```json
{
  "consequence_greedy_vs_highest_error_rate@b10": {
    "delta_overall_ex": 0.0006,
    "p_overall_ex": 0.8955,
    "d_overall_ex": 0.0626,
    "delta_damaged_nodes": 0.4,
    "p_damaged_nodes": 0.3739,
    "d_damaged_nodes": 0.4472,
    "delta_worst_node_ex": 0.0065
  },
  "consequence_ip_vs_highest_error_rate@b10": {
    "delta_overall_ex": -0.0,
    "p_overall_ex": 0.9943,
    "d_overall_ex": -0.0034,
    "delta_damaged_nodes": 0.6,
    "p_damaged_nodes": 0.0705,
    "d_damaged_nodes": 1.0954,
    "delta_worst_node_ex": -0.0131
  },
  "consequence_greedy_vs_highest_error_rate@b20": {
    "delta_overall_ex": 0.0119,
    "p_overall_ex": 0.0526,
    "d_overall_ex": 1.2197,
    "delta_damaged_nodes": -0.2,
    "p_damaged_nodes": 0.3739,
    "d_damaged_nodes": -0.4472,
    "delta_worst_node_ex": 0.0197
  },
  "consequence_ip_vs_highest_error_rate@b20": {
    "delta_overall_ex": 0.0042,
    "p_overall_ex": 0.2293,
    "d_overall_ex": 0.6339,
    "delta_damaged_nodes": 0.8,
    "p_damaged_nodes": 0.0993,
    "d_damaged_nodes": 0.9562,
    "delta_worst_node_ex": 0.036
  },
  "consequence_greedy_vs_highest_error_rate@b30": {
    "delta_overall_ex": 0.0073,
    "p_overall_ex": 0.3352,
    "d_overall_ex": 0.4895,
    "delta_damaged_nodes": 0.2,
    "p_damaged_nodes": 0.3739,
    "d_damaged_nodes": 0.4472,
    "delta_worst_node_ex": 0.0098
  },
  "consequence_ip_vs_highest_error_rate@b30": {
    "delta_overall_ex": 0.0028,
    "p_overall_ex": 0.0493,
    "d_overall_ex": 1.2479,
    "delta_damaged_nodes": 0.2,
    "p_damaged_nodes": 0.3739,
    "d_damaged_nodes": 0.4472,
    "delta_worst_node_ex": 0.0197
  },
  "consequence_greedy_vs_highest_error_rate@b50": {
    "delta_overall_ex": -0.0008,
    "p_overall_ex": 0.8263,
    "d_overall_ex": -0.1048,
    "delta_damaged_nodes": -0.4,
    "p_damaged_nodes": 0.1778,
    "d_damaged_nodes": -0.7303,
    "delta_worst_node_ex": 0.0262
  },
  "consequence_ip_vs_highest_error_rate@b50": {
    "delta_overall_ex": 0.0011,
    "p_overall_ex": 0.782,
    "d_overall_ex": 0.1324,
    "delta_damaged_nodes": 0.6,
    "p_damaged_nodes": 0.3046,
    "d_damaged_nodes": 0.5262,
    "delta_worst_node_ex": -0.0066
  }
}
```
