# The StudyBot agent: four tools over MCP, tested on choosing the right one

This page explains what was built, how to run it, how it is measured, and what the measurement
does and does not show. Numbers are in [Results](#results); a number appears there only after it
was measured.

## 1. The idea in plain words

The normal StudyBot pipeline is fixed: every question goes through the same steps (retrieve, then
answer). An **agent** is different: a language model is given a list of tools and *decides* which
to call, in what order, and when it has enough to answer.

```
question ──► model ──► "call lookup_module('Reinforcement Learning')"
                ▲                       │
                │                       ▼
                └───── tool result ◄── MCP server (runs the tool, read-only)
model ──► "Prof. Dr. Stefan Ultes is responsible."   (plain text = the final answer)
```

**MCP** (Model Context Protocol) is the standard way to offer tools to a model. The server says
"I have these tools, here are their names, descriptions and argument types"; any MCP client (this
agent, Claude Desktop, an IDE) can use them without custom glue. The agent never has the tool list
written into its code: it reads it from the server.

## 2. The four tools

| tool | what it does | where its facts come from |
|---|---|---|
| `search_regulations(query)` | passages of the three official documents | the StudyBot retriever (dense + reranker, without the automatic query translation: the model writes its own query), or BM25 only with `--retriever bm25` |
| `lookup_module(module)` | ECTS, person responsible, frequency, language, exam, prerequisites of one module | parsed from the module handbook text |
| `exam_deadlines(topic)` | time limits for exams and the master's thesis | a table of 12 rules, each with a verbatim quote of its source |
| `compute_credits(modules)` | ECTS total of passed modules, ECTS missing to 120, whether the 60 ECTS for thesis admission are reached | sums the handbook's ECTS |

Design decisions worth knowing:

- **Nothing is made up.** Every rule in `exam_deadlines` stores a fragment of the German source
  sentence, and a test fails if that fragment is not in the source passage. The tool says openly
  that calendar dates of a given semester are not in the documents.
- **`compute_credits` is a check of arithmetic, not of the study plan.** It does not check the
  minimum and maximum of each module group (A1 to A5). Its answer says so.
- **All tools are marked read-only** (`readOnlyHint` in the MCP annotations).
- The code is in `src/studybot/agent_tools.py` (plain functions, tested without MCP),
  `mcp_server.py` (the MCP wrapper), `agent.py` (the loop) and `agent_eval.py` (the measurement).

## 3. Run it

Set up once (Ollama must be running, with a model that supports tools):

```bash
pip install -e ".[agent,dense]"      # dense: for the full retriever
ollama pull qwen2.5:7b               # already installed? then skip
```

One question:

```bash
python -m studybot.agent "Who is responsible for Reinforcement Learning?" \
    --model qwen2.5:7b --base-url http://localhost:11434/v1
```

The 30-question measurement:

```bash
# local model
python -m studybot.agent_eval --model qwen2.5:7b --base-url http://localhost:11434/v1 \
    --out results_agent_qwen7b

# Gemini through the same code (the key is read from .env)
python -m studybot.agent_eval --model gemini-3.5-flash-lite --reasoning low \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai \
    --out results_agent_gemini

# no model at all: proves the pipeline works (this is what CI runs)
make agent-mock
```

## 4. How it is measured

30 questions in `data/eval/agent_questions.jsonl`, German and English:

| group | questions | example |
|---|---:|---|
| one tool | 20 | "Who is responsible for the module Reinforcement Learning?" |
| two tools | 5 | "Who is responsible for Deep Learning, and how long is the processing time of the thesis?" |
| no tool | 5 | "What is 17 times 3?" |

Each question lists the tools it needs, and the facts a correct answer contains.

| measure | definition |
|---|---|
| tool-choice accuracy | the **set** of tools called equals the expected set. Order, repeated calls and the arguments do not count. For a no-tool question, calling any tool is wrong. |
| answer correctness | every expected fact occurs in the final answer (plain text match, `a|b` means either). No judge model, so it is free and repeatable, and strict about wording. |
| steps | model calls per question (one tool needs at least two: the call, then the answer) |
| latency | seconds per question for the whole loop |

Where two tools can reasonably answer the same question, the question lists the second option
(`also_ok`). That applies to 9 of the 30 questions: the five deadline questions (`search_regulations`
can answer from the same passage) and four others where a second tool is also reasonable. This is stated here because it makes tool-choice accuracy
slightly easier than a strict one-answer scoring.

**The questions are checked.** A test runs each question's gold tool calls on the real documents
and fails if an expected fact is missing in the output, so no question asks for something the
tools cannot give.

### Honest limits of the measurement

- 30 questions is small: one question is 3.3 percentage points. Do not read differences of one or
  two questions as a ranking of models.
- The test set was written by the same person who wrote the tools, so tool descriptions fit the
  questions. A new person would phrase questions differently.
- Answer correctness is a text match: a right answer in unexpected words counts as wrong, and a
  wrong answer that happens to contain the facts counts as right. It is not a judge's verdict.
- Latency of the local model depends on the laptop; Gemini's depends on the free tier.

## 5. Human in the loop

A tool that could change data (register for an exam, send an email) must not run just because a
model asked. In `run_agent`, every tool whose MCP annotations do **not** say `readOnlyHint` waits
for `confirm(name, arguments)`; without a confirmation it is not run, and the model is told that
the user declined. The command line asks in the terminal (`Allow? [y/N]`).

All four StudyBot tools are read-only, so the demo never asks. The pattern is tested with a fake
`register_exam` tool in `tests/test_agent.py`: it does not run without a yes, it runs after a yes,
and read-only tools never ask.

## 6. CI

The `agent` workflow downloads the official PDFs, builds the chunks, and runs the agent tests
(including the verbatim-quote check and the gold-call check). Then it runs the whole evaluation
with `mock-rules`, a rule-based stand-in for the model, and uploads the table.

What this proves: the MCP server starts, the agent reaches it, the tools return the expected facts,
and the scoring prints a table. What it does **not** prove: anything about how well a real model
chooses tools. The mock's rules were written with the questions in view, so its score is never
reported as a result.

## 7. Results

Measured on 14 December 2026 on a MacBook Air (local models through Ollama, retrieval with the
full StudyBot retriever on the laptop), 30 questions, temperature 0. Raw per-question files are in
`results_agent_qwen2.5_7b/`, `results_agent_qwen2.5_14b/` and `results_agent_gemini/`.

| model | tool choice | answer correct | model calls per question | latency per question (median / p90) |
|---|---:|---:|---:|---:|
| qwen2.5:7b (local) | **26/30** | 23/30 | 1.83 | 4.3 s / 10.1 s |
| qwen2.5:14b (local) | 24/30 | 23/30 | 1.67 | 10.1 s / 38.0 s |
| gemini-3.5-flash-lite (free key) | **29/30** | **29/30** | 2.23 | 10.9 s / 43.7 s |

By group (tool choice / answer correct):

| group | 7b | 14b | Gemini |
|---|---:|---:|---:|
| one tool (20) | 19 / 14 | 16 / 15 | 19 / 19 |
| two tools (5) | 2 / 5 | 3 / 3 | 5 / 5 |
| no tool (5) | 5 / 4 | 5 / 5 | 5 / 5 |

What the numbers say, and what they do not:

- **Tool choice is good, even for a 7B model on a laptop.** It never called a tool for a
  question that needs none (5/5 for all three models) and picked the right single tool 19 times
  out of 20. Its weak point is the two-tool questions: it often stopped after the first tool
  (it handled 2 of 5).
- **The 14B model was not better than the 7B model.** The differences between 24, 26 and 29 are
  a few questions out of 30, and runs vary: an earlier round of the same models, before two
  fixes described below, gave 26 and 25. Read it as "7B and 14B are about equal on this set, and
  Gemini is ahead", not as a precise ranking.
- **Gemini was ahead on answers** (29 vs 23). Its one miss, d05, is a loop: after the right tool
  it searched five more times and hit the 6-call limit without answering. Its latency is the free
  tier's (rate limits and waiting), not a measure of the model.
- **The local latency figures include the slow part of the pipeline:** the retriever (embedding
  and reranking) runs on the laptop for every search. A lookup question takes 2 to 3 seconds, a
  search question 8 to 14 seconds with the 7B model.

### Why the questions failed

| cause | questions | note |
|---|---|---|
| the model invented an argument | m03 (7b): module code `INetW-EA-M`; t03 (7b): German module name | the tool returns "no match" and the model gave up or guessed |
| the model skipped a needed second tool | 7b: t02, t03, t05 | for t02 and t05 the one tool it used (`compute_credits`) already returns the 60-ECTS threshold and the answers were right, so these are scored strictly |
| bad output of the 14B model | 14b: m03, d01, t04 (Thai or garbled text), s02, t02 (empty reply) | a known weakness of Qwen models with tool prompts; it is not a tool problem |
| wrong arithmetic without a tool | 7b: n02 ("17 times 3" answered 42) | the tool choice was right, the maths was not |
| scoring is a strict text match | 14b: c03 (said the student cannot register, in other words), d04 ("ein Monat" instead of "einen Monat") | the answers are right; counted wrong. Not changed after the fact |
| a loop | Gemini: d05 | six model calls without a final answer |

### What was changed after the first runs

The first complete round showed two faults in the code, both fixed before the numbers above:

1. Gemini 3 needs the "thought signature" of each tool call sent back; without it every question
   with a tool failed with a 400 error. The agent now returns it unchanged.
2. `search_regulations` let the model choose how many passages to fetch, and the 7B model chose one
   each time. The server now always returns five.

No question and no scoring rule was changed after seeing results.

## 8. Interview notes

- **Why MCP and not just function calling?** Function calling is how a model asks for a call; MCP
  is how a tool provider describes its tools once, so any client can use them. Here the agent reads
  the schema from the server instead of duplicating it.
- **Why a text match and not an LLM judge?** Cost (no paid key) and repeatability. The price is
  strictness about wording, which section 4 states.
- **What would break it?** A tool description that the small model misreads; a question that needs
  three or more tools; wrong arguments (the score checks which tools, not what was passed).
- **How would you make a data-changing tool safe?** Confirmation before running (built), plus
  narrow arguments, an audit log, and a dry-run mode. Only the first exists here.
