"""Tests for the agent tools, the MCP server, the agent loop and the evaluation scoring.

Most tests use a tiny set of made-up chunks. The tests that need the real documents are skipped
unless data/processed/chunks.jsonl exists (the `agent` CI job builds it)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from studybot import agent_eval, agent_tools
from studybot.agent import ModelReply, ScriptedModel, make_model, open_session, run_agent
from studybot.ingest import Chunk, load_chunks

REAL_CHUNKS = Path("data/processed/chunks.jsonl")
QUESTIONS = Path("data/eval/agent_questions.jsonl")


def chunk(cid, doc, section, title, text, page=1):
    return Chunk(
        cid, doc, "Title", "v1", section, title, page, page, f"[{doc} | {section}]", text, 10
    )


MODULE_TEXT = (
    "Module AB-CD-M Demo Module 6 ECTS / 180 h Person responsible for module: Prof. Dr. Ada Test\n"
    "Frequency: every winter Recommended semester: M\n"
    "prerequisites for the module: none\nLanguage: English Frequency: every winter"
)
FIXTURE = [
    chunk("mhb:ab:0", "mhb-isss-2024", "Modul AB-CD-M", "Demo Module", MODULE_TEXT),
    chunk(
        "mhb:ef:0",
        "mhb-isss-2024",
        "Modul EF-GH-M",
        "Other Module",
        "Module EF-GH-M Other Module 12 ECTS / 360 h Person responsible for module: Prof. Bo Demo",
    ),
    chunk(
        "apo:p16:0",
        "apo-wiai-2026",
        "§ 16",
        "Thesis",
        "Die Frist kann um höchstens einen Monat verlängert werden.",
    ),
]


@pytest.fixture()
def chunks_file(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(c.__dict__) for c in FIXTURE), encoding="utf-8")
    return str(path)


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- tools


def test_modules_are_parsed_from_the_handbook_text():
    modules = agent_tools.parse_modules(FIXTURE)
    m = modules["ab-cd-m"]
    assert (m.ects, m.responsible, m.frequency) == (6, "Prof. Dr. Ada Test", "every winter")
    assert modules["ef-gh-m"].ects == 12


def test_lookup_finds_by_code_without_suffix_and_by_name():
    modules = agent_tools.parse_modules(FIXTURE)
    assert json.loads(agent_tools.lookup_module(modules, "ab-cd"))["code"] == "AB-CD-M"
    assert json.loads(agent_tools.lookup_module(modules, "Other Module"))["code"] == "EF-GH-M"
    assert "error" in json.loads(agent_tools.lookup_module(modules, "Quantum Basket Weaving"))


def test_compute_credits_adds_counts_each_module_once_and_reports_unknown():
    modules = agent_tools.parse_modules(FIXTURE)
    out = json.loads(
        agent_tools.compute_credits(modules, ["AB-CD-M", "ab-cd-m", "EF-GH-M", "Nope-X"])
    )
    assert out["total_ects"] == 18
    assert out["remaining_to_120"] == 102
    assert out["unknown"] == ["Nope-X"]
    assert out["thesis_admission"]["reached"] is False


def test_thesis_admission_needs_60_ects():
    modules = {
        f"m{i}": agent_tools.Module(f"M{i}", "x", 6, None, None, None, None, None)
        for i in range(10)
    }
    out = json.loads(agent_tools.compute_credits(modules, [f"M{i}" for i in range(10)]))
    assert out["total_ects"] == 60 and out["thesis_admission"]["reached"] is True


def test_exam_deadlines_matches_topic_and_falls_back_to_all_rules():
    topic = json.loads(agent_tools.exam_deadlines("thesis extension"))
    assert "one month" in topic["rules"][0]["rule"]
    nothing = json.loads(agent_tools.exam_deadlines("zzz"))
    assert len(nothing["rules"]) == len(agent_tools.DEADLINES)


def test_search_regulations_cuts_long_passages():
    long = chunk("x:0", "apo", "§ 1", "T", "wort " * 1000)
    out = agent_tools.search_regulations(lambda q, k: [long], "wort", 1, max_chars=100)
    assert out.endswith("[...]") and len(out) < 300


@pytest.mark.skipif(not REAL_CHUNKS.exists(), reason="needs data/processed/chunks.jsonl")
def test_every_deadline_quotes_its_source_verbatim():
    by_id = {c.chunk_id: c for c in load_chunks(REAL_CHUNKS)}
    for d in agent_tools.DEADLINES:
        assert d.span in by_id[d.chunk_id].text, d.key


# ---------------------------------------------------------------- MCP server and agent loop


def test_server_lists_four_read_only_tools(chunks_file):
    async def go():
        async with open_session(chunks_file, "bm25") as session:
            return (await session.list_tools()).tools

    tools = run(go())
    assert sorted(t.name for t in tools) == [
        "compute_credits",
        "exam_deadlines",
        "lookup_module",
        "search_regulations",
    ]
    assert all(t.annotations.read_only_hint for t in tools)


def test_agent_calls_a_tool_through_mcp_and_answers(chunks_file):
    model = ScriptedModel(
        [
            ModelReply(
                "", [{"id": "1", "name": "lookup_module", "arguments": {"module": "AB-CD-M"}}]
            ),
            ModelReply("It is 6 ECTS."),
        ]
    )

    async def go():
        async with open_session(chunks_file, "bm25") as session:
            return await run_agent("How many ECTS is AB-CD-M?", session, model)

    trace = run(go())
    assert trace.tools_used == ["lookup_module"] and trace.model_calls == 2
    assert '"ects": 6' in trace.runs[0].result and trace.answer == "It is 6 ECTS."


def test_unknown_tool_name_is_reported_to_the_model_not_raised(chunks_file):
    model = ScriptedModel(
        [
            ModelReply("", [{"id": "1", "name": "delete_everything", "arguments": {}}]),
            ModelReply("ok"),
        ]
    )

    async def go():
        async with open_session(chunks_file, "bm25") as session:
            return await run_agent("q", session, model)

    trace = run(go())
    assert "no tool called" in trace.runs[0].result and trace.error is None


def test_agent_stops_after_max_steps(chunks_file):
    again = ModelReply(
        "", [{"id": "1", "name": "exam_deadlines", "arguments": {"topic": "thesis"}}]
    )
    model = ScriptedModel([again, again, again])

    async def go():
        async with open_session(chunks_file, "bm25") as session:
            return await run_agent("q", session, model, max_steps=3)

    trace = run(go())
    assert trace.error and "no final answer" in trace.error and len(trace.runs) == 3


# ---------------------------------------------------------------- human in the loop


class FakeSession:
    """Offers one read-only and one data-changing tool, and records what actually ran."""

    def __init__(self):
        self.executed: list[str] = []
        read_only = SimpleNamespace(read_only_hint=True)
        self.tools = [
            SimpleNamespace(name="look", description="", input_schema={}, annotations=read_only),
            SimpleNamespace(
                name="register_exam", description="", input_schema={}, annotations=None
            ),
        ]

    async def list_tools(self):
        return SimpleNamespace(tools=self.tools)

    async def call_tool(self, name, args):
        self.executed.append(name)
        return SimpleNamespace(content=[SimpleNamespace(text=f"{name} done")], is_error=False)


def _calls(*names):
    return ModelReply("", [{"id": str(i), "name": n, "arguments": {}} for i, n in enumerate(names)])


def test_data_changing_tool_does_not_run_without_confirmation():
    session = FakeSession()
    model = ScriptedModel([_calls("look", "register_exam"), ModelReply("done")])
    trace = run(run_agent("q", session, model))
    assert session.executed == ["look"]
    assert trace.runs[1].confirmed is False and "did not confirm" in trace.runs[1].result


def test_data_changing_tool_runs_after_the_user_says_yes_and_read_only_never_asks():
    session, asked = FakeSession(), []

    def confirm(name, args):
        asked.append(name)
        return True

    model = ScriptedModel([_calls("look", "register_exam"), ModelReply("done")])
    trace = run(run_agent("q", session, model, confirm=confirm))
    assert asked == ["register_exam"] and session.executed == ["look", "register_exam"]
    assert trace.runs[0].confirmed is None and trace.runs[1].confirmed is True


# ---------------------------------------------------------------- evaluation scoring


def test_tool_choice_compares_sets_and_accepts_listed_alternatives():
    q = {"expected": ["exam_deadlines"], "also_ok": [["search_regulations"]]}
    assert agent_eval.tool_choice_ok(q, ["exam_deadlines", "exam_deadlines"])
    assert agent_eval.tool_choice_ok(q, ["search_regulations"])
    assert not agent_eval.tool_choice_ok(q, ["exam_deadlines", "search_regulations"])
    assert agent_eval.tool_choice_ok({"expected": []}, []) and not agent_eval.tool_choice_ok(
        {"expected": []}, ["lookup_module"]
    )


def test_facts_are_all_required_and_alternatives_work():
    q = {"facts": ["six months|6 months", "ledig"]}
    assert agent_eval.facts_ok(q, "Prof. Ledig; the thesis takes 6 Months.")
    assert not agent_eval.facts_ok(q, "Prof. Ledig.")
    assert not agent_eval.facts_ok({"facts": []}, "  ")


def test_question_file_is_well_formed():
    rows = agent_eval.load_questions(QUESTIONS)
    kinds = [agent_eval.kind_of(r) for r in rows]
    assert len(rows) == 30 and len({r["id"] for r in rows}) == 30
    assert kinds.count("two tools") >= 5 and kinds.count("no tool") >= 5
    valid = {"search_regulations", "lookup_module", "exam_deadlines", "compute_credits"}
    assert all(set(r["expected"]) <= valid for r in rows)


@pytest.mark.skipif(not REAL_CHUNKS.exists(), reason="needs data/processed/chunks.jsonl")
def test_gold_tool_calls_produce_every_expected_fact():
    """The questions are answerable: run each question's gold calls on the real documents and
    check that the expected facts are in their output."""
    chunks = load_chunks(REAL_CHUNKS)
    modules, search = agent_tools.parse_modules(chunks), agent_tools.bm25_searcher(chunks)
    run_tool = {
        "search_regulations": lambda a: agent_tools.search_regulations(search, a["query"]),
        "lookup_module": lambda a: agent_tools.lookup_module(modules, a["module"]),
        "exam_deadlines": lambda a: agent_tools.exam_deadlines(a["topic"]),
        "compute_credits": lambda a: agent_tools.compute_credits(modules, a["modules"]),
    }
    for q in agent_eval.load_questions(QUESTIONS):
        if not q["gold_calls"]:
            continue
        out = " ".join(run_tool[c["tool"]](c["args"]) for c in q["gold_calls"])
        assert agent_eval.facts_ok(q, out), q["id"]
        assert {c["tool"] for c in q["gold_calls"]} == set(q["expected"]), q["id"]


@pytest.mark.skipif(not REAL_CHUNKS.exists(), reason="needs data/processed/chunks.jsonl")
def test_offline_evaluation_runs_end_to_end(tmp_path):
    out = tmp_path / "res"
    code = agent_eval.main(
        ["--model", "mock-rules", "--retriever", "bm25", "--out", str(out), "--limit", "8"]
    )
    summary = json.loads((out / "summary.json").read_text())
    assert code == 0 and summary["n"] == 8 and summary["errors"] == 0
    assert (out / "results.jsonl").exists() and "tool choice" in (out / "summary.md").read_text()


def test_make_model_picks_the_offline_stand_in():
    assert make_model("mock-rules").name == "mock-rules"


def test_gemini_thought_signature_goes_back_with_the_call(chunks_file):
    """Gemini 3 answers 400 if the signature it attached to a tool call is not sent back."""
    seen = []

    class Spy(ScriptedModel):
        def chat(self, messages, tools):
            seen.append(json.loads(json.dumps(messages)))
            return super().chat(messages, tools)

    sig = {"google": {"thought_signature": "abc"}}
    call = {
        "id": "1",
        "name": "exam_deadlines",
        "arguments": {"topic": "thesis"},
        "extra_content": sig,
    }
    model = Spy([ModelReply("", [call]), ModelReply("done")])

    async def go():
        async with open_session(chunks_file, "bm25") as session:
            return await run_agent("q", session, model)

    run(go())
    assistant = [m for m in seen[1] if m["role"] == "assistant"][0]
    assert assistant["tool_calls"][0]["extra_content"] == sig
