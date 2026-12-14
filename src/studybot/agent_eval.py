"""Measure the agent: does it pick the right tools, is the answer right, how many steps, how fast.

    python -m studybot.agent_eval --model qwen2.5:7b --base-url http://localhost:11434/v1 \\
        --out results_agent_qwen7b
    python -m studybot.agent_eval --model mock-rules --retriever bm25     # offline, no model
    python -m studybot.agent_eval --model gemini-3.5-flash-lite --reasoning low \\
        --base-url https://generativelanguage.googleapis.com/v1beta/openai

The 30 questions are in data/eval/agent_questions.jsonl. Each has the tools it needs
(`expected`: one, two, or none), optional other acceptable tool sets (`also_ok`, used where two
tools can reasonably answer), and `facts` the answer must contain.

Scores
    tool choice   the set of tools called equals `expected` (or one of `also_ok`). Order, repeated
                  calls and arguments do not count. A question that needs no tool is correct only
                  if no tool was called.
    answer        every fact occurs in the final answer ('a|b' means a or b). No judge model:
                  a plain text check, so the number is strict about wording and cheap to rerun.
    steps         model calls per question (a question with one tool needs two: call, then answer).
    latency       seconds per question, whole loop.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from studybot.agent import Trace, make_model, open_session, run_agent


def kind_of(question: dict) -> str:
    n = len(question["expected"])
    return {1: "one tool", 2: "two tools", 0: "no tool"}[n]


def tool_choice_ok(question: dict, used: list[str]) -> bool:
    accepted = [set(question["expected"]), *map(set, question.get("also_ok", []))]
    return set(used) in accepted


def _norm(text: str) -> str:
    return " ".join(text.casefold().replace(" ", " ").split())


def facts_ok(question: dict, answer: str) -> bool:
    """Every fact (any of its '|' alternatives) occurs in the answer. No facts: any answer."""
    text = _norm(answer)
    if not text:
        return False
    return all(any(_norm(a) in text for a in fact.split("|")) for fact in question["facts"])


def score(question: dict, trace: Trace) -> dict:
    used = trace.tools_used
    return {
        "id": question["id"],
        "kind": kind_of(question),
        "lang": question["lang"],
        "expected": question["expected"],
        "used": used,
        "tool_ok": tool_choice_ok(question, used),
        "answer_ok": trace.error is None and facts_ok(question, trace.answer),
        "model_calls": trace.model_calls,
        "seconds": round(trace.seconds, 2),
        "error": trace.error,
        "answer": trace.answer,
    }


def _pct(rows: list[dict], key: str) -> str:
    n = sum(1 for r in rows if r[key])
    return f"{n}/{len(rows)}"


def summarize(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["kind"]].append(r)
    seconds = sorted(r["seconds"] for r in rows)
    return {
        "n": len(rows),
        "tool_choice": sum(r["tool_ok"] for r in rows),
        "answer_correct": sum(r["answer_ok"] for r in rows),
        "both": sum(r["tool_ok"] and r["answer_ok"] for r in rows),
        "errors": sum(1 for r in rows if r["error"]),
        "mean_model_calls": round(statistics.mean(r["model_calls"] for r in rows), 2),
        "median_seconds": round(statistics.median(seconds), 1),
        "p90_seconds": round(seconds[int(0.9 * (len(seconds) - 1))], 1),
        "by_kind": {
            k: {
                "n": len(g),
                "tool_choice": sum(r["tool_ok"] for r in g),
                "answer_correct": sum(r["answer_ok"] for r in g),
            }
            for k, g in groups.items()
        },
    }


def table(model: str, rows: list[dict]) -> str:
    s = summarize(rows)
    lines = [
        f"Model: {model}   questions: {s['n']}   errors: {s['errors']}",
        "",
        "| group | questions | tool choice | answer correct |",
        "|---|---:|---:|---:|",
    ]
    for kind in ("one tool", "two tools", "no tool"):
        if kind in s["by_kind"]:
            g = s["by_kind"][kind]
            n = g["n"]
            lines.append(f"| {kind} | {n} | {g['tool_choice']}/{n} | {g['answer_correct']}/{n} |")
    n = s["n"]
    lines.append(f"| **all** | {n} | **{s['tool_choice']}/{n}** | **{s['answer_correct']}/{n}** |")
    lines += [
        "",
        f"model calls per question (mean): {s['mean_model_calls']}   "
        f"latency per question: median {s['median_seconds']} s, p90 {s['p90_seconds']} s",
    ]
    wrong = [r for r in rows if not r["tool_ok"]]
    if wrong:
        lines += ["", "wrong tool choice:"]
        lines += [f"  {r['id']}: expected {r['expected']}, used {r['used']}" for r in wrong]
    return "\n".join(lines)


def load_questions(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def evaluate(questions: list[dict], model, chunks: str, retriever: str, max_steps: int):
    rows, traces = [], []
    async with open_session(chunks, retriever) as session:
        for i, q in enumerate(questions, start=1):
            trace = await run_agent(q["question"], session, model, max_steps=max_steps)
            row = score(q, trace)
            rows.append(row)
            traces.append(trace)
            mark = "ok " if row["tool_ok"] and row["answer_ok"] else "BAD"
            print(
                f"[{i:2d}/{len(questions)}] {mark} {q['id']}  {row['used']}  {row['seconds']} s",
                flush=True,
            )
    return rows, traces


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=os.environ.get("STUDYBOT_LLM", "mock-rules"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--reasoning", default="", help="Gemini only, for example: low")
    parser.add_argument("--questions", default="data/eval/agent_questions.jsonl")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--retriever", choices=["full", "bm25"], default="full")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--out", default="", help="folder for results.jsonl and summary.md")
    parser.add_argument("--min-tool-choice", type=int, default=0, help="exit 1 below this")
    args = parser.parse_args(argv)

    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    model = make_model(args.model, args.base_url, args.reasoning)
    rows, traces = asyncio.run(
        evaluate(questions, model, args.chunks, args.retriever, args.max_steps)
    )
    text = table(args.model, rows)
    print("\n" + text)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "results.jsonl").open("w", encoding="utf-8") as f:
            for row, trace in zip(rows, traces, strict=True):
                f.write(
                    json.dumps({**row, "runs": [asdict(r) for r in trace.runs]}, ensure_ascii=False)
                    + "\n"
                )
        (out / "summary.md").write_text(text + "\n", encoding="utf-8")
        (out / "summary.json").write_text(
            json.dumps(summarize(rows), indent=2) + "\n", encoding="utf-8"
        )
    ok = sum(r["tool_ok"] for r in rows)
    if ok < args.min_tool_choice:
        print(f"tool choice {ok} is below the minimum {args.min_tool_choice}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
