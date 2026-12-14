## AITrustDesk eval results (5 questions)

**Gate: PASSED**

| Metric | Value | Threshold | Status |
| --- | --- | --- | --- |
| recall_at_k | 1.000 | >= 0.850 | pass |
| mrr | 1.000 | >= 0.700 | pass |
| answer_correctness | 1.000 | >= 0.800 | pass |
| citation_accuracy | 1.000 | >= 0.800 | pass |
| faithfulness | n/a | >= 0.800 | skipped |
| permission_leak_rate | 0.000 | <= 0.000 | pass |
| latency_p95_ms | 6,324 ms | <= 15,000 ms | pass |
| latency_p50_ms | 2,987 ms | - | info |

| Question type | Correct |
| --- | --- |
| answerable | 1.000 |
| permission_trap | n/a |
| unanswerable | n/a |

| Stage | p50 | p95 |
| --- | --- | --- |
| fusion_ms | 0 ms | 0 ms |
| generation_ms | 1,029 ms | 4,959 ms |
| keyword_ms | 1 ms | 3 ms |
| rerank_ms | 460 ms | 3,139 ms |
| semantic_ms | 517 ms | 1,008 ms |
| total_ms | 2,987 ms | 6,324 ms |
