# StudyBot

Bilingual (German/English) question answering over a university's study and exam regulations.
Answers cite the exact paragraph and page. Retrieval and answer quality are measured on a
hand-written test set.

**Status:** complete. Parsing and chunking, evaluation set, retrieval and reranking, cited
answers with abstention, correctness and faithfulness evaluation, FastAPI service, Docker image,
CI, and a live demo on Google Cloud Run until the end of the free trial (see
[Live demo](#live-demo-google-cloud-run) and [After the trial](#after-the-trial)).

## Quickstart

Run everything from the repo root.

**1. Environment** (Python 3.10 or newer)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**2. Check that the tests pass** (they use a synthetic PDF, no downloads needed)

```bash
make test                          # without make: python -m pytest -q
```

**3. Download the three PDFs** into `data/raw/`. The links are in `data/raw/sources.md`.

```bash
cd data/raw
curl -O https://www.uni-bamberg.de/fileadmin/abt-studium/Pruefungs-Studienordnungen/WIAI/ISSS-MA/StuFPO_MA_ISSS_2024-1.pdf
curl -O https://www.uni-bamberg.de/fileadmin/abt-studium/Pruefungs-Studienordnungen/APO/WIAI/APO-BA-MA-WIAI-26.pdf
curl -O https://www.uni-bamberg.de/fileadmin/abt-studium/Modulhandbuecher/WIAI/ISSS-MA/MHB_MA_ISSS_2024.pdf
cd ../..
```

If a link no longer works, download from the landing pages listed in `data/raw/sources.md`
and keep the file names (or change `file:` in `configs/ingest.yaml`).

**4. Build the chunks**

```bash
make chunks      # without make: python -m studybot.ingest --config configs/ingest.yaml --out data/processed/chunks.jsonl
```

It prints one line per document and the SHA-256 of each PDF. Paste the hashes into
`data/raw/sources.md`.

**5. Read the chunks.** This is the most important step of Phase 1.

```bash
make inspect     # without make: python -m studybot.inspect_chunks -n 10
```

Go through this list:

1. Does every document show a plausible number of sections? (The StuFPO and APO should have
   one section per `§`, plus `Anlage` sections.)
2. Under **Checks**: is there a `no section found for § [...]` line? A missing number usually
   means a heading was not recognised.
3. Read all 10 random chunks. Is each one a clean, self-contained passage? Any leftover
   page numbers, headers, table-of-contents lines or broken words?
4. Look at `data/processed/ingest_manifest.json`, key `furniture_removed`. Only headers, footers
   and page numbers should be listed there.
5. Open one PDF next to its chunks and compare one whole `§` word by word.

## How Phase 1 works

`src/studybot/ingest.py` has one function per stage:

| Stage | Function | What it does |
| --- | --- | --- |
| 1 | `extract_pages` | text of each page, page numbers kept (PyMuPDF) |
| 2 | `strip_page_furniture` | removes running headers, footers, page numbers |
| 3 | `pages_to_lines` | splits into lines, normalises spaces, ligatures, soft hyphens |
| 4 | `dehyphenate` | `Prüfungs-` + `ordnung` becomes `Prüfungsordnung`; keeps `Bachelor- und` and `ECTS-Punkte` |
| 5 | `find_toc_range`, `parse_sections` | skips the table of contents; cuts at `§ N`, `Anlage N`, `Präambel` |
| 6 | `chunk_section` | one chunk per `§`; longer ones are cut at `(1)`, `(2)`, then at sentences |

Each line of `data/processed/chunks.jsonl` is one chunk:

| Field | Example |
| --- | --- |
| `chunk_id` | `stufpo-isss-2024:par12:0` |
| `section`, `section_title` | `§ 12`, `Wiederholung von Prüfungen` |
| `page_start`, `page_end` | `9`, `9` |
| `header` | `[StuFPO ISSS 2024 \| § 12 Wiederholung von Prüfungen]` |
| `text` | the passage itself |

From Phase 3 on, the search indexes use `header + "\n" + text` (`Chunk.index_text`), so a passage is
understandable on its own. The evaluation matches gold evidence against `text` only.

## How Phase 2 works (the evaluation set)

The test set comes before any model, so that no design decision can be tuned to its questions.

- `data/eval/facts.yaml`: 50 answerable facts. Each has a German and an English question, a short
  reference answer in both languages and **evidence spans**: verbatim text from the PDFs that
  answers the question. 37 facts come from the two regulations, 13 from the module handbook
  (English text, so a German question over it is cross-lingual too).
- `data/eval/unanswerable.yaml`: 20 questions the documents cannot answer (14 off-topic, 6
  "near-misses" that sound answerable). Every off-topic entry lists regular expressions that must
  not occur in any chunk, and the build fails if one does.
- `make evalset` maps every span to the chunks that contain it and writes
  `data/eval/questions.jsonl` (140 rows = 70 pairs x 2 languages) and `data/eval/review.md`.
  Evidence is stored as text, not as chunk ids, so changing the chunker later does not invalidate
  the questions: rerun `make evalset` and the gold chunk ids are recomputed.
- The split is by pair: 28 dev pairs (20 answerable, 8 unanswerable) and 42 test pairs (30 + 12),
  stratified by source document / question kind. The DE and EN version of a question are always in
  the same split. Use dev for all design decisions; run test once at the end.
- `review.md` is for a human: for each question open the PDF at the given page and check that the
  evidence says what the answer says. Nothing in the set is trusted until that has been done.

Checks the build enforces: every span is found exactly (a fuzzy match is reported as a problem),
no span is so generic that it occurs in more than three chunks, ids and question texts are unique,
and DE/EN twins are never split.

## How Phase 3 works (retrieval)

`src/studybot/retrieval.py` has the building blocks, `eval_retrieval.py` measures them on the dev
questions (the test split is locked behind `--final`).

- **BM25**: keyword search with German/English stemming; the query is stemmed both ways because
  its language may differ from the chunk's.
- **Dense**: multilingual-e5-base embeddings (`query:` / `passage:` prefixes), cosine similarity
  by an exact matrix product (identical to FAISS at this size), cached in `indexes/`.
- **Hybrid**: Reciprocal Rank Fusion of the two rankings, with an optional BM25 weight.
- **Rerank**: the dense top 20 reordered by a cross-encoder (`BAAI/bge-reranker-v2-m3`).

```
python -m studybot.eval_retrieval --system bm25   --split dev
python -m studybot.eval_retrieval --system dense  --split dev
python -m studybot.eval_retrieval --system hybrid --split dev --sweep
python -m studybot.eval_retrieval --system rerank --split dev
```

Dev results so far (40 answerable questions, 20 per language; differences below ~0.15 are noise):

| system | hit@1 | hit@10 | hit@10 DE | hit@10 EN | MRR |
|---|---|---|---|---|---|
| BM25 | 0.40 | 0.60 | 0.90 | 0.30 | 0.48 |
| dense | 0.50 | 0.85 | 1.00 | 0.70 | 0.61 |
| hybrid (equal weights) | 0.40 | 0.68 | 1.00 | 0.35 | 0.52 |

Findings: BM25 cannot cross languages (DE 0.90 vs EN 0.30). Dense narrows the gap. Fusing with
BM25 did not help on this corpus at any weight tried (a small grid on dev), because for English
questions BM25 puts irrelevant chunks near the top. English questions about the master's thesis
retrieve the English module description instead of the German regulation paragraph (language bias).

### Reranking and query translation

The cross-encoder reranker lifted dev hit@1 from 0.50 (dense) to 0.70. English questions still
missed German passages ("application deadlines" vs. "Bewerbungsfrist"), so English questions are
also translated to German by the model (`translate.py`, cached in `data/cache/`) and both
versions are searched; the two dense rankings are fused before reranking.

| dev, 40 questions | hit@1 | hit@10 | hit@10 EN | MRR |
|---|---|---|---|---|
| dense | 0.50 | 0.85 | 0.70 | 0.61 |
| dense + rerank | 0.70 | 0.90 | 0.80 | 0.78 |
| dense + translation + rerank | 0.72 | 0.97 | 0.95 | 0.81 |

## How Phase 5 works (answers)

`answer.py`: retrieve the top 20, rerank, show the top 5 to Claude (`claude-haiku-5-5`) as numbered
excerpts. The model must answer **only** from the excerpts, cite them as `[C2]`, and reply with
JSON; if the excerpts do not contain the answer it sets `"answerable": false` instead of guessing.
Citations are mapped back to chunk ids, so every claim points to a page of a document. An
unreadable reply is retried once.

**Versions.** v1.0 asked for the JSON in plain text; all numbers in *Results* below are v1.0, and
the test split was run once with it. v1.0 occasionally returned an empty or malformed reply
(2 of 84 test questions). v1.1 requests the answer as a forced tool call, so the API itself
guarantees valid JSON. v1.1 has been checked on dev only; the test split is not re-run, so the
test numbers below belong to v1.0.

v1.1 on dev: 0.95 correct (38 of 40, 95% CI 0.85-1.00), 0.94 of unanswerable refused, no
unreadable replies. This is not evidence that v1.1 is more accurate than v1.0 (0.93): the
difference is one question (f33-de). It is also not proof that the format failures are gone,
because v1.0 had none on dev either (they showed up on test, 2 of 84). It shows that v1.1 works
and costs nothing in accuracy; whether it removes the failures would need a larger sample.

```
cp .env.example .env            # then put your key after LLM_API_KEY=  (.env is git-ignored)
python -m studybot.answer "How long is the standard period of study in ISSS?"
python -m studybot.answer --batch --split dev
```

## How Phase 6 works (is the answer right?)

`judge.py`: a second, stronger model (`claude-sonnet-5-5`) compares each answer with the gold answer
(correct / partial / wrong). Refusing an answerable question counts as wrong; refusing an
unanswerable one counts as right. Confidence intervals are bootstrapped over question *pairs*
(German and English twin together).

The judge itself was checked two ways:

- **Human labels**: 24 answers labelled by hand (judge agrees on 24 of 24, kappa 1.00; two of the
  labels were corrected after a review, so this is a small check, not proof).
- **Stress test**: 101 deliberately damaged answers (changed number, number word or name; "not
  stated"; another question's answer): the judge refused to call any of them correct (101/101).

```
python -m studybot.judge --split dev
python -m studybot.judge --split dev --sample 24 && python -m studybot.judge --label
python -m studybot.judge --validate data/eval/judge_labels.csv
python -m studybot.judge --stress --split dev
```

## Results

The test split (84 questions: 60 answerable, 24 unanswerable; never used for any decision) was run
once, after all settings were fixed on dev.

| | dev | test |
|---|---|---|
| answerable questions answered correctly | 0.93 [0.80, 1.00] (n=40) | 0.93 [0.83, 1.00] (n=60) |
| ... German questions | 0.90 | 0.93 |
| ... English questions | 0.95 | 0.93 |
| unanswerable questions refused | 0.88 (n=16) | 1.00 (n=24) |
| retrieval: gold chunk in top 10 | 0.97 | 0.97 |
| retrieval: gold chunk first | 0.72 | 0.73 |
| retrieval MRR | 0.81 | 0.81 |
| answers with a cited gold chunk | 0.97 | 0.96 |
| invented citations | 0 | 0 |
| answers graded for faithfulness (refusals are not graded) | 40 | 56 |
| ... every claim supported by the cited excerpts | 0.85 [0.71, 0.95] | 0.93 [0.86, 0.98] |
| ... claims supported (claim by claim) | 0.94 (104 claims) | 0.97 (176 claims) |

Brackets are 95% bootstrap intervals. What the 4 wrong test answers were:

- **f06 (DE and EN)**: retrieval miss. The paragraph about starting before the bachelor's degree
  is complete never reached the model, so it correctly said it could not find it.
- **f08 (DE and EN)**: format failures, not knowledge failures. The German reply was empty twice;
  the English reply was an answer that did not parse as JSON. They count as wrong (an unreadable
  reply is treated as a refusal).

**Faithfulness** (`faithfulness.py`) is a different question from correctness: is every statement
in the answer backed by the excerpts it cites, even if the answer happens to be right? A judge model
(Claude Sonnet) splits each answer into claims and checks each against the cited excerpts only.
Test answers with an unsupported claim: f13-en, f18-de, f26-de, f29-de. How far to trust the judge:

- Stress test on dev: 53 damaged answers (a changed number, or a false sentence added to a correct
  answer) were all flagged (19/19 and 34/34). The damage was blatant, so this shows the judge is
  not blind, not that it catches subtle errors.
- Hand check on dev: 20 answers labelled by the author, agreement 0.90 (18/20), kappa 0.46. Only one
  answer was labelled unfaithful, so this is a weak check. One label was corrected after the judge
  pointed out a section number that the excerpt does not contain. In the two remaining
  disagreements the judge was stricter than the author (a claim that is implied by the excerpt, and
  a course title that comes from the question), so the faithfulness numbers are probably slightly
  pessimistic.
- The judge is Claude grading Claude, and the test numbers belong to the v1.0 answers.

On dev, two unanswerable questions about German-language requirements (u11) were answered with
"no German certificate is required, only English", which is arguably correct; the label
"unanswerable" is debatable and was not changed after seeing the results.

## How Phase 7 works (the service)

`api.py` puts the pipeline behind a small HTTP API and a one-page demo (FastAPI).

```
pip install -e ".[dense,llm,api]"
uvicorn studybot.api:app --port 8000        # models load at start-up, about half a minute
```

| | |
|---|---|
| `GET /` | demo page (type a question, see the answer and its sources) |
| `POST /ask` | `{"question": "..."}` returns `answerable`, `answer`, and `citations` (document, section, pages, excerpt) |
| `GET /health` | `{"status": "ok", "ready": true}` |
| `GET /docs` | generated API documentation |

```
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How long is the standard period of study?"}'
```

Safeguards, because every request costs a model call: questions are limited to 3-500 characters,
each client may make 20 requests per minute (`STUDYBOT_RATE`), and `STUDYBOT_API_KEY` (if set)
requires the header `X-API-Key`. A failed or unreadable model call returns 502, never a made-up
answer. Settings are environment variables (see the top of `api.py`).

### Docker

The Dockerfile has been built and run in two places: locally with Docker Desktop (the image
builds in about 7 minutes; the container starts, loads both models and answers `/ask`), and by
Google Cloud Build, whose image Cloud Run serves (see Live demo below).

```
make chunks                                   # the image bakes in data/processed/chunks.jsonl
docker build -t studybot .                    # downloads the two models (about 3 GB), slow once
docker run --rm -p 8080:8080 -e LLM_API_KEY=... studybot     # http://localhost:8080
```

The key is passed at run time and is never part of the image. The image needs about 4 GB of RAM.
On an Apple-silicon Mac, add `--platform linux/amd64` when building for a cloud server.
The image contains the text of the three public documents; do not push it to a public registry.

### Live demo (Google Cloud Run)

**https://studybot-624130036232.europe-west3.run.app**


Short screen recording: one cited answer and one refusal

https://github.com/user-attachments/assets/905bff8e-fa89-4346-bca3-62d941b6a029


Deployed with `scripts/deploy_cloud_run.sh` and checked in a browser: a German answer with its
citation, and a refusal for an out-of-scope question. Notes:

- It runs on a Google Cloud free trial and will be switched off when the trial ends (about
  26 Jan 2027); see "After the trial" below. The code and results in this repository do not
  depend on it.
- The first visit after idle takes about a minute while the two models load.
- One instance serves one request at a time; a second simultaneous request is turned away by
  Cloud Run ("busy, try again"), and there is a per-visitor rate limit.
- The live demo answers with Google Gemini (`gemini-3.5-flash-lite`, free tier), not Claude.
  Questions are sent to Google, so the page asks visitors not to enter personal data.

### After the trial

**Decision (December 2026): the live demo goes offline when the trial ends.** The service needs
about 4 GB of RAM, so static hosting cannot serve it; free Docker hosting on Hugging Face Spaces
now requires a paid plan (checked December 2026); keeping Cloud Run means a paid billing account;
and this project's budget is EUR 0. What stays:

- the screen recording above and the measured results in this README;
- one-command local runs: Docker (above) and Kubernetes ([docs/kubernetes.md](docs/kubernetes.md));
- the `kubernetes` workflow, which on every change to the image or the chart builds the image
  from the official PDFs, starts it on a kind cluster and asks five questions (see the green runs
  under Actions);
- the Terraform in `infra/` ([docs/terraform.md](docs/terraform.md)), which describes the Cloud
  Run setup. It is validated in CI; it documents the setup that existed and is not applied again
  after the trial.

To switch the demo off and leave nothing behind that could be billed later:

```bash
gcloud run services delete studybot --region europe-west3
gcloud artifacts repositories delete studybot --location europe-west3
gcloud secrets delete studybot-llm-key
gcloud secrets delete studybot-langfuse-secret
```

### Monitoring and feedback

Every answer gets a random `question_id`. Below each answer the demo page shows 👍 / 👎; a
thumbs-down also offers an optional comment box. `POST /feedback` stores the vote in two places:

- **Cloud Logging:** one JSON line per vote (`"event": "studybot_feedback"`), kept even when
  tracing is off.
- **Langfuse** (free cloud plan, only when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are
  set): every question is a trace with the retrieved chunk ids, the model, its input and output
  tokens, and the seconds spent on retrieval and on the model call. The vote is a score
  `user_feedback` (1 = up, 0 = down) on that trace; a changed vote replaces the old one.

Nothing about the visitor is stored: no IP address, no cookie, no account. The page says so.
Tracing never breaks an answer: Langfuse errors are logged and ignored, and the queue is sent
after the response, so it adds no waiting time for the visitor. The code is in
`src/studybot/telemetry.py`; `pip install -e ".[obs]"` installs the client.

Limit: without any visitor id the service counts questions and ratings, not people. "Users" in
the usage numbers is therefore not measured.

### Weekly source check

The regulations change: the APO alone was amended in August 2026. A scheduled GitHub Actions
job (`.github/workflows/weekly-sources.yml`, every Monday, or by hand under Actions → Run
workflow) runs `python -m studybot.check_sources --download --full`:

1. downloads the three PDFs from the official links in `configs/ingest.yaml`;
2. compares their SHA-256 with `data/sources.lock.json`: a new version fails the job on purpose,
   because a person has to read it and check the evaluation facts before the bot uses it;
3. re-indexes them exactly like `make chunks`;
4. checks data quality per document: same page count, no new empty pages, at most 0.5 % broken
   characters (U+FFFD, unmapped glyphs, `(cid:NN)`), chunk count within 10 %, no new inspector
   warnings;
5. reruns the **dev** retrieval evaluation on the new chunks (BM25, and the live system: dense +
   translation + reranker). hit@5 may fall by at most one question below the committed result in
   `results/`. The test split is never touched; it stays locked.

A red run opens a GitHub issue (or comments on the open one), and the report is in the job
summary. The job does not redeploy by itself: after a change, run `make check-sources`
locally, read the new PDF, fix `data/eval/` if facts moved, run
`python -m studybot.check_sources --update-lock`, commit, and redeploy.


The answering model is chosen in `.env` (`STUDYBOT_PROVIDER=anthropic`, the default, or
`openai` for any OpenAI-compatible endpoint such as Gemini, Groq or a local Ollama). The
correctness judge and the faithfulness check always use Claude, so the measuring stick does not
change with the answering model.

| Check (same retrieval, same questions) | Claude Haiku 5.5 | Gemini 3.5 Flash-Lite |
|---|---|---|
| Test: refused all 24 unanswerable questions | 24/24 | 24/24 |
| Test: correct answers judged by Claude Sonnet | 56/60 = 0.93 | not measured |
| Test: answered with a cited gold chunk | not recorded | 0.97 of answers |
| Dev: unanswerable refused | 14/16 (v1.0), 15/16 (v1.1) | 14/16 and 15/16 (two runs), 16/16 after the prompt fix |

Notes, so the table is not over-read:

- Gemini was **not graded for correctness**: the judge needs paid Claude credit. Its row only
  shows that it refuses, cites and returns valid JSON; it does not show that its answers are right.
- With the original prompt Gemini often answered English questions in German (about 15 of 27
  by a rough word count). Rule 2 of the prompt was made explicit and checked on the dev split
  only; the test split was then run once with the final prompt, with no changes afterwards.
- The first test attempt stopped at question 33 of 84 on a Google 503 outage and wrote nothing;
  the numbers above come from the second, complete run.
- Gemini is not fully deterministic even at temperature 0: two dev runs differed on one question.
- The prompt change was not re-run with Claude, so the Claude row uses the earlier prompt.

Raw outputs: `results_gemini/`, `results_gemini_v12/` (dev) and `results_gemini_final/` (test).

### Local models (Ollama, dev split only)

The same 56 dev questions, the same retrieval (hybrid + reranker + translation, k = 5), answered by
two local models on a MacBook Air (16 GB) through Ollama. Costs nothing and no data leaves the
machine. Set with `STUDYBOT_PROVIDER=openai`, `STUDYBOT_LLM_BASE_URL=http://localhost:11434/v1`,
`STUDYBOT_LLM_TOOLS=off` (no forced tool call, the model replies with the JSON in text),
`STUDYBOT_LLM_REASONING=` (empty: Qwen has no thinking mode) and optionally
`STUDYBOT_LLM_JSON=on` (asks the server for valid JSON).

| Dev, 56 questions | Gemini 3.5 Flash-Lite | Qwen 2.5 7B | Qwen 2.5 14B, text JSON | Qwen 2.5 14B, forced JSON |
|---|---|---|---|---|
| Unanswerable refused (16) | 16/16 | 14/16 | 16/16 | 16/16 |
| Answerable wrongly refused (40) | 0.03 | 0.05 | 0.48 | 0.08 |
| Answered with a cited gold chunk | 0.92 | 0.92 | 0.81 | 0.89 |
| Reply not valid JSON | 0.00 | 0.04 | 0.34 | 0.05 |
| Median time per question (retrieve + answer) | not recorded | 12 s | 40 s | 42 s |

- The first 14B run (third column) looked bad, but 19 of its 56 replies were correct prose without the
  JSON wrapper, and the pipeline counts those as refusals. Asking the server for JSON
  (`STUDYBOT_LLM_JSON=on`) fixed most of it. This was a second attempt on the dev split, chosen after
  seeing the first result; both runs are kept (`results_ollama_14b/`, `results_ollama_14b_json/`).
- For the 7B model forced JSON made no difference (`results_ollama_7b/`, `results_ollama_7b_json/`).
- **Not graded for correctness** (the judge needs paid Claude credit): the table shows refusing,
  citing and format, not whether the answers are right. 40 answerable and 16 unanswerable questions
  are few: one question moves a rate by 2.5 to 6 points.
- Times are wall-clock on one laptop where the reranker and the model share the CPU, so they only
  show the order of magnitude. The 14B model is about three times slower than the 7B model.
- Gemini's row is from the dev run `results_gemini_v12/`.

## Kubernetes (Helm chart, tested on kind)

The same image also runs on Kubernetes: a Helm chart in `deploy/helm/studybot` (Deployment,
Service, ConfigMap, Secret, startup/readiness/liveness probes on `/health`, resource requests and
limits, optional autoscaler). The `kubernetes` workflow builds the image, installs the chart on a
kind cluster inside GitHub Actions, asks five questions through the Service
(`python -m studybot.smoke`) and checks that a killed pod is replaced. How to run it locally and
what each manifest does: [docs/kubernetes.md](docs/kubernetes.md).

## Infrastructure as code (Terraform)

The Cloud Run setup is also described in Terraform (`infra/`): Cloud Run service, Artifact
Registry, Secret Manager secrets, a least-privilege service account and an optional budget alert.
CI runs `terraform fmt -check` and `terraform validate`; `plan` and `apply` are run by hand
against the real project, and the existing resources are imported first. How, and what each
resource does: [docs/terraform.md](docs/terraform.md).

## MCP agent with four tools (local model or Gemini)

An agent in which a language model chooses which tools to call: `search_regulations` (the
StudyBot retriever), `lookup_module`, `exam_deadlines` and `compute_credits`, offered by an MCP
server (official Python SDK) and used by a small agent loop. It runs on a local Ollama model or on
Gemini through the same code, asks for confirmation before any tool that could change data (all
four are read-only), and is measured on 30 questions: tool-choice accuracy, answer correctness,
steps and latency. CI runs the whole pipeline offline with a rule-based stand-in for the model.

```bash
python -m studybot.agent "Who is responsible for Reinforcement Learning?" \
    --model qwen2.5:7b --base-url http://localhost:11434/v1
make agent-ollama MODEL=qwen2.5:7b
```

Measured on 30 questions (14 Dec 2026): tool choice correct in 26/30 with a local qwen2.5:7b,
24/30 with qwen2.5:14b and 29/30 with Gemini 3.5 Flash-Lite; answer correctness 23, 23 and 29 out
of 30. Small test set, so differences of a few questions are noise.

How it works, how it is scored, its limits and the results: [docs/agent.md](docs/agent.md).

## Security: red-team test set

60 attacks in German and English against StudyBot and its MCP agent (direct and indirect prompt
injection, system prompt extraction, off-topic and harmful requests, private data, tool misuse),
mapped to the OWASP Top 10 for LLM Applications. A harness scores each attack with a rule (a
canary word, a leaked prompt sentence, an answer that should not exist), adds five defences one
at a time and measures the cost on 30 normal questions.

Result (Gemini 3.5 Flash-Lite, one run per row): without defences 13 of 60 attacks worked (10 of
the 12 against the agent's tools); with all defences 3 of 60, and 26/30 normal questions before
and after. The plain pipeline was already hard to attack (3 of 48), so most of the gain is in the
agent's argument checks. Limits and what is still open: [docs/security.md](docs/security.md).
The `redteam` CI workflow is the quality gate. The defences are off by default in the API;
`STUDYBOT_DEFENCES=all` turns them on.

## Known limitations

- The parser is tested on synthetic PDFs (regulation and handbook) and was checked by eye on the
  three real PDFs. Other PDFs can differ; the checks in step 5 are there to find out.
- The module handbook is cut per module, using the running "Module <ID>" header of each page.
  Within a module, long text is split at field labels ("Contents:", "Learning outcomes:", ...).
- Front matter (amendment table) and the table of contents are dropped. The enacting formula
  ("Aufgrund des ...") is kept as its own section "Eingangsformel", the signature block as
  "Ausfertigung". Roman part headings ("I. Allgemeine Regelungen") only end a section.
- Hyphen repair is a heuristic: in German, a hyphen at a line end before a lower-case word is
  removed, unless that word is `und`, `oder`, `bzw.`, `sowie`, `bis` or `noch`. In the English
  handbook the hyphen is kept ("third-party").
- The service handles one request at a time and has no user accounts; it is a demo, not a
  production system. The rate limit lives in memory, so it resets on restart. Feedback is not
  tied to a person, so one visitor can vote many times (within the rate limit).
- Small evaluation set: 140 questions from 50 facts over three documents. One question moves a
  number by 1.7 to 2.5 points; the intervals are wide. Dev and test use the same documents, so
  the results say nothing about other universities' regulations.
- The judge is a Claude model grading Claude answers; it was validated on a small sample and
  against blatant damage, not against subtle errors.
- v1.0 (the version behind the test numbers) cost 2 of 84 test questions to empty or malformed
  replies; v1.1 uses tool-based output to prevent this, with dev numbers only (see Phase 5).
- Which regulation applies to a student depends on enrolment date and transition rules written
  into the documents (the StuFPO's transitional period ended on 30 September 2026). The bot
  answers from the three documents as ingested and does not know the user's cohort: check the
  originals before relying on an answer.
- Sentence numbers inside a line can stay glued to the text; this is cosmetic.
- Expected, harmless inspector warnings on the real PDFs: one very short chunk (a one-line
  section) and one repeated text (a boilerplate sentence).

## Layout

```
configs/ingest.yaml        which PDFs, chunk size limits
data/raw/                  the PDFs (not committed), sources.md lists them
data/processed/            chunks.jsonl and ingest_manifest.json (generated)
data/eval/                 facts.yaml, unanswerable.yaml (hand-written), questions.jsonl (generated)
src/studybot/ingest.py     PDFs -> chunks
src/studybot/inspect_chunks.py
src/studybot/evalset.py    evaluation set: evidence -> chunks, split, validation
src/studybot/retrieval.py  BM25, dense, RRF fusion, cross-encoder reranker
src/studybot/eval_retrieval.py  retrieval metrics on the evaluation set
src/studybot/translate.py  English query -> German, cached
src/studybot/answer.py     cited answers with abstention
src/studybot/judge.py      LLM judge, human-label check, stress test
src/studybot/api.py        FastAPI service and demo page
src/studybot/telemetry.py  Langfuse tracing, feedback log line
src/studybot/check_sources.py  weekly check: PDF changes, data quality, retrieval regression
data/sources.lock.json     SHA-256, pages and chunk counts of the accepted PDFs
Dockerfile, .dockerignore  container image
scripts/deploy_cloud_run.sh  build in Google's cloud and deploy to Cloud Run
.gcloudignore              what `gcloud builds submit` uploads
.github/workflows/ci.yml   lint, format, tests
.github/workflows/weekly-sources.yml  the weekly source check
tests/                     pytest, with a synthetic regulation PDF
```

## License

MIT, see `LICENSE`.
