# Fin-RAG-Eval Benchmark Report

- **Dataset:** `golden_tcs_q3.json`
- **Top-K:** `5`
- **Generated:** `2026-12-28 19:11 UTC`
- **Quality Gate (Primary Mode):** **PASS**

## Summary Comparison

| Metric | DENSE | HYBRID |
|---|---:|---:|
| Hit@K | 100.00% | 100.00% |
| MRR@K | 0.9444 | 0.9444 |
| Fact Recall | 66.67% | 88.89% |
| Citation Page Precision | 66.67% | 88.89% |
| Refusal Accuracy | 100.00% | 100.00% |
| Grounded Answer Rate | 66.67% | 88.89% |
| Avg Latency (ms) | 4256.8 | 8752.3 |
| Total Tokens | 16044 | 16093 |

## Per-Case Breakdown (`DENSE`)

| Case ID | Category | Retrieved | Cited | Fact Recall | Refusal OK |
|---|---|---|---|---:|---|
| `q01_headline_metrics` | headline | [3, 1, 3, 13, 20] | [3, 3] | 100% | PASS |
| `q02_headcount_attrition` | people | [3, 3, 1, 8, 11] | [3, 3] | 100% | PASS |
| `q03_india_market_growth` | table_lookup | [3, 7, 22, 8, 13] | [] | 0% | FAIL |
| `q04_bfsi_vertical` | table_lookup | [8, 3, 13, 7, 20] | [] | 0% | FAIL |
| `q05_clients_100m_quarter_trap` | quarter_comparison | [9, 3, 3, 1, 8] | [9] | 100% | PASS |
| `q06_diversity_learning` | people | [11, 11, 3, 11, 23] | [11, 11] | 100% | PASS |
| `q07_cash_flow_summary` | annexure_table | [15, 3, 1, 20, 13] | [15] | 100% | PASS |
| `q08_ind_as_crore_trap` | multi_standard | [20, 3, 1, 13, 13] | [] | 0% | FAIL |
| `q09_currency_usd_rate` | annexure_table | [22, 3, 13, 20, 8] | [22] | 100% | PASS |
| `q10_unanswerable_fy27_guidance` | refusal_trap | [8, 4, 1, 7, 5] | [] | N/A | PASS |
| `q11_unanswerable_competitor` | refusal_trap | [3, 13, 17, 20, 8] | [] | N/A | PASS |
| `q12_unanswerable_ceo_pay` | refusal_trap | [1, 23, 20, 14, 20] | [] | N/A | PASS |

## Per-Case Breakdown (`HYBRID`)

| Case ID | Category | Retrieved | Cited | Fact Recall | Refusal OK |
|---|---|---|---|---:|---|
| `q01_headline_metrics` | headline | [3, 3, 4, 17, 1] | [3, 3] | 100% | PASS |
| `q02_headcount_attrition` | people | [3, 11, 9, 3, 1] | [3] | 100% | PASS |
| `q03_india_market_growth` | table_lookup | [3, 7, 22, 4, 5] | [] | 0% | FAIL |
| `q04_bfsi_vertical` | table_lookup | [8, 3, 7, 4, 13] | [8] | 100% | PASS |
| `q05_clients_100m_quarter_trap` | quarter_comparison | [9, 3, 20, 5, 3] | [9] | 100% | PASS |
| `q06_diversity_learning` | people | [11, 11, 11, 1, 3] | [11, 11] | 100% | PASS |
| `q07_cash_flow_summary` | annexure_table | [15, 3, 20, 1, 5] | [15] | 100% | PASS |
| `q08_ind_as_crore_trap` | multi_standard | [20, 3, 13, 20, 20] | [20, 20] | 100% | PASS |
| `q09_currency_usd_rate` | annexure_table | [22, 3, 17, 13, 20] | [22] | 100% | PASS |
| `q10_unanswerable_fy27_guidance` | refusal_trap | [4, 8, 5, 7, 1] | [] | N/A | PASS |
| `q11_unanswerable_competitor` | refusal_trap | [3, 5, 4, 4, 5] | [] | N/A | PASS |
| `q12_unanswerable_ceo_pay` | refusal_trap | [1, 2, 22, 15, 23] | [] | N/A | PASS |
