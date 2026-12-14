Model: qwen2.5:7b   questions: 30   errors: 0

| group | questions | tool choice | answer correct |
|---|---:|---:|---:|
| one tool | 20 | 19/20 | 16/20 |
| two tools | 5 | 3/5 | 3/5 |
| no tool | 5 | 5/5 | 4/5 |
| **all** | 30 | **27/30** | **23/30** |

model calls per question (mean): 1.8   latency per question: median 4.0 s, p90 6.4 s

wrong tool choice:
  s05: expected ['search_regulations'], used []
  t02: expected ['compute_credits', 'search_regulations'], used ['compute_credits']
  t03: expected ['search_regulations', 'lookup_module'], used ['lookup_module']
