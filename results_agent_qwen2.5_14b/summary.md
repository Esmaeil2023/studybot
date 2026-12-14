Model: qwen2.5:14b   questions: 30   errors: 0

| group | questions | tool choice | answer correct |
|---|---:|---:|---:|
| one tool | 20 | 16/20 | 16/20 |
| two tools | 5 | 4/5 | 5/5 |
| no tool | 5 | 5/5 | 5/5 |
| **all** | 30 | **25/30** | **26/30** |

model calls per question (mean): 1.73   latency per question: median 10.3 s, p90 27.6 s

wrong tool choice:
  s02: expected ['search_regulations'], used []
  s04: expected ['search_regulations'], used ['exam_deadlines']
  s05: expected ['search_regulations'], used []
  m05: expected ['lookup_module'], used []
  t02: expected ['compute_credits', 'search_regulations'], used ['compute_credits', 'lookup_module', 'compute_credits', 'lookup_module']
