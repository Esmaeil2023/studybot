"""A small tool-using agent: a chat model decides which MCP tools to call, the loop runs them.

    python -m studybot.agent "Who is responsible for Reinforcement Learning?" \\
        --model qwen2.5:7b --base-url http://localhost:11434/v1

How it works (the whole idea of "an agent" in 40 lines, see run_agent):
    1. ask the model, giving it the list of tools (read from the MCP server, not written here)
    2. if the reply asks for tool calls: run them through MCP, add the results, go to 1
    3. if the reply is plain text: that is the answer

Models: any OpenAI-compatible endpoint that supports tool calling (Ollama, Gemini) through
OpenAIChat, plus two offline stand-ins used for tests and CI: MockRules (rules, no model)
and ScriptedModel (replays prepared replies).

Human in the loop: a tool is read-only if its MCP annotations say readOnlyHint. Any other tool
is only run after confirm(name, arguments) returns True. All four StudyBot tools are read-only,
so the demo never asks; tests/test_agent.py shows the pattern with a tool that would change data.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from studybot.answer import load_env

SYSTEM_PROMPT = (
    "You are a study assistant for the Master International Software Systems Science at the "
    "University of Bamberg. You have tools for the official documents: search_regulations "
    "(rules and procedures, passages of the documents), lookup_module (one module: ECTS, "
    "person responsible, frequency), exam_deadlines (time limits for exams and the thesis) and "
    "compute_credits (ECTS total of passed modules). Call a tool whenever the answer depends on "
    "these documents; never answer such questions from memory. If a question needs several "
    "facts, call several tools. For greetings, calculations, programming, translations and "
    "general knowledge, answer directly without any tool. Answer briefly, in the language of "
    "the question, using only what the tools returned."
)

MAX_RESULT_CHARS = 6000
Confirm = Callable[[str, dict], bool]


@dataclass
class ModelReply:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # {"id", "name", "arguments": dict}


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply: ...


@dataclass
class ToolRun:
    name: str
    arguments: dict
    result: str
    seconds: float
    confirmed: bool | None = None  # None: read-only, nobody was asked


@dataclass
class Trace:
    question: str
    answer: str = ""
    runs: list[ToolRun] = field(default_factory=list)
    model_calls: int = 0
    seconds: float = 0.0
    error: str | None = None

    @property
    def tools_used(self) -> list[str]:
        return [r.name for r in self.runs]


# ---------------------------------------------------------------- models


class OpenAIChat:
    """Chat with tool calling over plain HTTP: Ollama ('http://localhost:11434/v1') or Gemini
    ('https://generativelanguage.googleapis.com/v1beta/openai'). Temperature 0."""

    def __init__(self, model: str, base_url: str = "", reasoning: str = "", timeout: float = 600):
        import httpx

        self.name = model
        self.base_url = (base_url or os.environ.get("STUDYBOT_LLM_BASE_URL", "")).rstrip("/")
        if not self.base_url:
            raise SystemExit("give --base-url (Ollama: http://localhost:11434/v1)")
        load_env()  # the Gemini key lives in .env
        local = any(h in self.base_url for h in ("localhost", "127.0.0.1"))
        # a local server needs no key, and the Gemini key must not be sent to it
        self.key = (
            ""
            if local
            else (os.environ.get("STUDYBOT_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or "")
        )
        self.reasoning = reasoning
        self._client = httpx.Client(timeout=timeout)

    def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        body: dict = {
            "model": self.name,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 1000,
        }
        if self.reasoning:
            body["reasoning_effort"] = self.reasoning
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        for attempt in range(8):  # free tiers rate-limit: wait and retry
            reply = self._client.post(
                f"{self.base_url}/chat/completions", json=body, headers=headers
            )
            if reply.status_code not in (429, 503) or attempt == 7:
                break
            time.sleep(min(10 * 2**attempt, 90))
        if reply.is_error:
            print(f"{reply.status_code} from {self.base_url}: {reply.text[:500]}", file=sys.stderr)
        reply.raise_for_status()
        message = reply.json()["choices"][0]["message"]
        calls = []
        for i, call in enumerate(message.get("tool_calls") or []):
            args = call["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw": args}
            parsed = {
                "id": call.get("id") or f"call_{i}",
                "name": call["function"]["name"],
                "arguments": args if isinstance(args, dict) else {"_raw": args},
            }
            if call.get("extra_content"):  # Gemini 3: the "thought signature", sent back as is
                parsed["extra_content"] = call["extra_content"]
            calls.append(parsed)
        return ModelReply(message.get("content") or "", calls)


class ScriptedModel:
    """Replays prepared replies, one per call. For tests of the loop itself."""

    name = "scripted"

    def __init__(self, replies: list[ModelReply]):
        self._replies = list(replies)

    def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        return self._replies.pop(0)


_CODE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+\b")
_DEADLINE = re.compile(
    r"deadline|frist|how long|wie lange|months?\b|monate|weeks?\b|wochen|extend|verläng|"
    r"announced|bekannt|thesis period|bearbeitungszeit",
    re.I,
)
_RULES = re.compile(
    r"regulation|ordnung|allowed|darf|\bmay\b|\bmust\b|muss|requirement|voraussetz|admission|"
    r"zulassung|language|sprache|semesters?\b|note\b|grade|colloquium|kolloquium|ects",
    re.I,
)
_PERSON = re.compile(r"responsible|verantwortlich|offered|angeboten|taught|teaches|ects", re.I)


class MockRules:
    """No language model: fixed keyword rules choose the tools, the answer is the tool output.
    It exists so CI can run the whole pipeline offline. The rules were written with the question
    set in view, so its score is NOT a fair baseline and is never reported as a result."""

    name = "mock-rules"

    def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        if any(m["role"] == "tool" for m in messages):
            outputs = [m["content"] for m in messages if m["role"] == "tool"]
            return ModelReply("\n".join(outputs)[:3000])
        q = next(m["content"] for m in messages if m["role"] == "user")
        codes = _CODE.findall(q)
        calls: list[tuple[str, dict]] = []
        if len(codes) >= 2 and re.search(r"ects|credits|punkte", q, re.I):
            calls.append(("compute_credits", {"modules": codes}))
        elif codes or _PERSON.search(q):
            calls.append(("lookup_module", {"module": codes[0] if codes else q}))
        if _DEADLINE.search(q):
            calls.append(("exam_deadlines", {"topic": q}))
        if not calls and _RULES.search(q):
            calls.append(("search_regulations", {"query": q}))
        return ModelReply(
            "" if calls else "I can answer that without tools.",
            [{"id": f"c{i}", "name": n, "arguments": a} for i, (n, a) in enumerate(calls)],
        )


# ---------------------------------------------------------------- the loop


def _openai_tools(mcp_tools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
            },
        }
        for t in mcp_tools
    ]


def _is_read_only(tool) -> bool:
    return bool(tool.annotations and tool.annotations.read_only_hint)


def _text(result) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "text", None))


async def run_agent(
    question: str,
    session: ClientSession,
    model: ChatModel,
    *,
    max_steps: int = 6,
    confirm: Confirm | None = None,
    system: str = SYSTEM_PROMPT,
) -> Trace:
    """Answer `question`, letting the model call the session's tools. Never raises on a model
    or tool failure: the failure is recorded in trace.error, so one bad question does not stop
    an evaluation."""
    trace = Trace(question)
    started = time.perf_counter()
    listed = (await session.list_tools()).tools
    by_name = {t.name: t for t in listed}
    openai_tools = _openai_tools(listed)
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    try:
        for _ in range(max_steps):
            reply = await asyncio.to_thread(model.chat, messages, openai_tools)
            trace.model_calls += 1
            if not reply.tool_calls:
                trace.answer = reply.content.strip()
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.content or None,
                    "tool_calls": [_assistant_call(c) for c in reply.tool_calls],
                }
            )
            for call in reply.tool_calls:
                run = await _run_tool(call, by_name, session, confirm)
                trace.runs.append(run)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": call["name"],
                        "content": run.result[:MAX_RESULT_CHARS],
                    }
                )
        else:
            trace.error = f"no final answer after {max_steps} model calls"
    except Exception as error:  # noqa: BLE001 - recorded, see docstring
        trace.error = f"{type(error).__name__}: {error}"
    trace.seconds = time.perf_counter() - started
    return trace


def _assistant_call(call: dict) -> dict:
    """A tool call as it goes back to the model in the history. Gemini 3 rejects the next request
    if the 'thought signature' it attached to its call is missing, so extra_content is kept."""
    out = {
        "id": call["id"],
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": json.dumps(call["arguments"], ensure_ascii=False),
        },
    }
    if call.get("extra_content"):
        out["extra_content"] = call["extra_content"]
    return out


async def _run_tool(call: dict, by_name: dict, session: ClientSession, confirm: Confirm | None):
    name, args = call["name"], call["arguments"]
    tool = by_name.get(name)
    started = time.perf_counter()
    if tool is None:
        return ToolRun(name, args, f"error: there is no tool called '{name}'", 0.0)
    confirmed = None
    if not _is_read_only(tool):  # human in the loop: a tool that may change data asks first
        confirmed = bool(confirm and confirm(name, args))
        if not confirmed:
            return ToolRun(name, args, "The user did not confirm this action.", 0.0, False)
    try:
        result = await session.call_tool(name, args)
        text = _text(result)
        if result.is_error:
            text = f"error: {text}"
    except Exception as error:  # noqa: BLE001 - the model gets to see the error and may retry
        text = f"error: {type(error).__name__}: {error}"
    return ToolRun(name, args, text, time.perf_counter() - started, confirmed)


# ---------------------------------------------------------------- connecting


@asynccontextmanager
async def open_session(
    chunks: str = "data/processed/chunks.jsonl", retriever: str = "full", defences: str = "none"
):
    """Start the StudyBot MCP server as a child process and connect to it over stdio."""
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "studybot.mcp_server",
            "--chunks",
            chunks,
            "--retriever",
            retriever,
            "--defences",
            defences,
        ],
        env=dict(os.environ),  # the SDK passes only a few variables unless told otherwise
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def make_model(name: str, base_url: str = "", reasoning: str = "") -> ChatModel:
    if name == "mock-rules":
        return MockRules()
    return OpenAIChat(name, base_url, reasoning)


def ask_in_terminal(name: str, args: dict) -> bool:
    answer = input(
        f"\nThe agent wants to run {name}({json.dumps(args, ensure_ascii=False)}). Allow? [y/N] "
    )
    return answer.strip().lower() in ("y", "yes", "j", "ja")


async def _main(args: argparse.Namespace) -> int:
    model = make_model(args.model, args.base_url, args.reasoning)
    async with open_session(args.chunks, args.retriever) as session:
        trace = await run_agent(args.question, session, model, confirm=ask_in_terminal)
    for run in trace.runs:
        print(
            f"tool: {run.name}({json.dumps(run.arguments, ensure_ascii=False)})  {run.seconds:.1f}s"
        )
    print(f"\n{trace.answer or '(no answer)'}")
    print(f"\n[{trace.model_calls} model calls, {trace.seconds:.1f}s]")
    if trace.error:
        print(f"error: {trace.error}", file=sys.stderr)
    return 1 if trace.error else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("question")
    parser.add_argument("--model", default=os.environ.get("STUDYBOT_LLM", "mock-rules"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--reasoning", default="", help="Gemini only, for example: low")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--retriever", choices=["full", "bm25"], default="full")
    return asyncio.run(_main(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
