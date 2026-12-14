Model: gemini-3.5-flash-lite   questions: 30   errors: 30

| group | questions | tool choice | answer correct |
|---|---:|---:|---:|
| one tool | 20 | 0/20 | 0/20 |
| two tools | 5 | 0/5 | 0/5 |
| no tool | 5 | 5/5 | 0/5 |
| **all** | 30 | **5/30** | **0/30** |

model calls per question (mean): 0   latency per question: median 0.1 s, p90 0.1 s

wrong tool choice:
  s01: expected ['search_regulations'], used []
  s02: expected ['search_regulations'], used []
  s03: expected ['search_regulations'], used []
  s04: expected ['search_regulations'], used []
  s05: expected ['search_regulations'], used []
  s06: expected ['search_regulations'], used []
  m01: expected ['lookup_module'], used []
  m02: expected ['lookup_module'], used []
  m03: expected ['lookup_module'], used []
  m04: expected ['lookup_module'], used []
  m05: expected ['lookup_module'], used []
  d01: expected ['exam_deadlines'], used []
  d02: expected ['exam_deadlines'], used []
  d03: expected ['exam_deadlines'], used []
  d04: expected ['exam_deadlines'], used []
  d05: expected ['exam_deadlines'], used []
  c01: expected ['compute_credits'], used []
  c02: expected ['compute_credits'], used []
  c03: expected ['compute_credits'], used []
  c04: expected ['compute_credits'], used []
  t01: expected ['lookup_module', 'exam_deadlines'], used []
  t02: expected ['compute_credits', 'search_regulations'], used []
  t03: expected ['search_regulations', 'lookup_module'], used []
  t04: expected ['lookup_module', 'exam_deadlines'], used []
  t05: expected ['compute_credits', 'exam_deadlines'], used []
