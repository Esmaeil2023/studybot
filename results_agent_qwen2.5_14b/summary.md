Model: qwen2.5:14b   questions: 30   errors: 0

| group | questions | tool choice | answer correct |
|---|---:|---:|---:|
| one tool | 20 | 18/20 | 16/20 |
| two tools | 5 | 3/5 | 4/5 |
| no tool | 5 | 5/5 | 5/5 |
| **all** | 30 | **26/30** | **25/30** |

model calls per question (mean): 2.07   latency per question: median 12.5 s, p90 30.1 s

wrong tool choice:
  s04: expected ['search_regulations'], used ['exam_deadlines']
  s05: expected ['search_regulations'], used []
  t02: expected ['compute_credits', 'search_regulations'], used ['compute_credits', 'lookup_module', 'lookup_module']
  t04: expected ['lookup_module', 'exam_deadlines'], used ['search_regulations']
