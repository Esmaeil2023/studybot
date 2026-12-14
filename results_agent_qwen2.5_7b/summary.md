Model: qwen2.5:7b   questions: 30   errors: 0

| group | questions | tool choice | answer correct |
|---|---:|---:|---:|
| one tool | 20 | 19/20 | 14/20 |
| two tools | 5 | 2/5 | 5/5 |
| no tool | 5 | 5/5 | 4/5 |
| **all** | 30 | **26/30** | **23/30** |

model calls per question (mean): 1.83   latency per question: median 4.3 s, p90 10.1 s

wrong tool choice:
  s05: expected ['search_regulations'], used []
  t02: expected ['compute_credits', 'search_regulations'], used ['compute_credits']
  t03: expected ['search_regulations', 'lookup_module'], used ['lookup_module', 'lookup_module']
  t05: expected ['compute_credits', 'exam_deadlines'], used ['compute_credits']
