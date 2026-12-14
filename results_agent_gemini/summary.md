Model: gemini-3.5-flash-lite   questions: 30   errors: 1

| group | questions | tool choice | answer correct |
|---|---:|---:|---:|
| one tool | 20 | 19/20 | 19/20 |
| two tools | 5 | 5/5 | 5/5 |
| no tool | 5 | 5/5 | 5/5 |
| **all** | 30 | **29/30** | **29/30** |

model calls per question (mean): 2.23   latency per question: median 10.9 s, p90 43.7 s

wrong tool choice:
  d05: expected ['exam_deadlines'], used ['exam_deadlines', 'search_regulations', 'search_regulations', 'search_regulations', 'search_regulations', 'search_regulations']
