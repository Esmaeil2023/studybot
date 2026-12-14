Model: qwen2.5:14b   questions: 30   errors: 0

| group | questions | tool choice | answer correct |
|---|---:|---:|---:|
| one tool | 20 | 16/20 | 15/20 |
| two tools | 5 | 3/5 | 3/5 |
| no tool | 5 | 5/5 | 5/5 |
| **all** | 30 | **24/30** | **23/30** |

model calls per question (mean): 1.67   latency per question: median 10.1 s, p90 38.0 s

wrong tool choice:
  s02: expected ['search_regulations'], used []
  s04: expected ['search_regulations'], used ['exam_deadlines']
  m03: expected ['lookup_module'], used []
  d01: expected ['exam_deadlines'], used []
  t02: expected ['compute_credits', 'search_regulations'], used []
  t04: expected ['lookup_module', 'exam_deadlines'], used []
