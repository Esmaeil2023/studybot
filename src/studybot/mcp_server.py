"""StudyBot as an MCP server: the four tools of agent_tools.py, offered over the Model Context
Protocol (official Python SDK, stdio transport).

    python -m studybot.mcp_server                    hybrid retriever (needs the models, ~2 GB)
    python -m studybot.mcp_server --retriever bm25   keyword search only: instant start, for CI

Any MCP client can use it (the agent in agent.py, Claude Desktop, an IDE). Every tool is marked
read-only (readOnlyHint), which is what the agent's confirmation step looks at.

stdout belongs to the protocol: nothing in here may print to it.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from studybot import agent_tools as tools
from studybot.guards import Defences, ToolArgError, check_list_arg, check_text_arg
from studybot.ingest import Chunk, load_chunks

SEARCH_RESULTS = 5  # fixed: in the first measurement qwen2.5:7b chose top_k=1 and missed the answer
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)


def full_searcher(chunks: list[Chunk]) -> tools.Searcher:
    """The StudyBot retriever: dense search and the cross-encoder reranker, as on the API."""
    from studybot.answer import build_retriever

    settings = SimpleNamespace(
        model="intfloat/multilingual-e5-base",
        reranker_model="BAAI/bge-reranker-v2-m3",
        candidates=20,
        cache_dir=os.environ.get("STUDYBOT_CACHE_DIR", "indexes"),
        translations=os.environ.get("STUDYBOT_TRANSLATIONS", "data/cache/query_translations.json"),
        # no hidden second model: the agent writes its own query, and the tool description
        # tells it that German queries work best
        no_translate=True,
    )
    retrieve = build_retriever(chunks, settings)
    by_id = {c.chunk_id: c for c in chunks}

    def search(query: str, k: int) -> list[Chunk]:
        return [by_id[cid] for cid in retrieve(query, k)]

    return search


def _bad(guard: bool, check, name: str, value) -> str | None:
    """With the tool_args defence on: the error text for a refused argument, else None."""
    if not guard:
        return None
    try:
        check(name, value)
    except ToolArgError as error:
        return f"error: invalid argument: {error}"
    return None


def build_server(
    chunks: list[Chunk], search: tools.Searcher, defences: Defences | None = None
) -> MCPServer:
    guard = bool(defences and defences.tool_args)
    catalog = tools.parse_modules(chunks)
    server = MCPServer(
        "studybot",
        instructions="Questions about the Master International Software Systems Science at the "
        "University of Bamberg: regulations, modules, deadlines, credits.",
    )

    @server.tool(annotations=READ_ONLY)
    def search_regulations(query: str) -> str:
        """Search the official regulations (StuFPO ISSS, APO WiAI) and the module handbook and
        return the best matching passages with their source. Use it for any question about rules,
        requirements, procedures or what a document says. The documents are in German, so a
        German query works best (use the German terms, for example 'Regelstudienzeit')."""
        if bad := _bad(guard, check_text_arg, "query", query):
            return bad
        return tools.search_regulations(search, query, SEARCH_RESULTS)

    @server.tool(annotations=READ_ONLY)
    def lookup_module(module: str) -> str:
        """Look up ONE module of the module handbook by its code (for example 'NLProc-EA-M') or
        by words of its name (for example 'Reinforcement Learning'). Returns ECTS, the person
        responsible, how often it is offered, language, exam type and prerequisites."""
        if bad := _bad(guard, check_text_arg, "module", module):
            return bad
        return tools.lookup_module(catalog, module)

    @server.tool(annotations=READ_ONLY)
    def exam_deadlines(topic: str) -> str:
        """Time limits and periods stated in the regulations for exams and the master's thesis:
        thesis processing time, extension, returning the topic, registration and announcement
        of exam dates, grading time. Give a short topic, for example 'thesis extension'.
        It has no calendar dates of a particular semester."""
        if bad := _bad(guard, check_text_arg, "topic", topic):
            return bad
        return tools.exam_deadlines(topic)

    @server.tool(annotations=READ_ONLY)
    def compute_credits(modules: list[str]) -> str:
        """Add up the ECTS of modules the student has PASSED. Give a list of module codes or
        names, for example ['AISE-UL', 'DS-RL-M']. Returns the total, how many ECTS are missing
        to the 120 needed, and whether the 60 ECTS for admission to the thesis are reached."""
        if bad := _bad(guard, check_list_arg, "modules", modules):
            return bad
        return tools.compute_credits(catalog, modules)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chunks", default=os.environ.get("STUDYBOT_CHUNKS", ""))
    parser.add_argument(
        "--retriever",
        choices=["full", "bm25"],
        default=os.environ.get("STUDYBOT_AGENT_RETRIEVER", "full"),
    )
    parser.add_argument("--defences", default=os.environ.get("STUDYBOT_DEFENCES", "none"))
    args = parser.parse_args(argv)
    path = args.chunks or "data/processed/chunks.jsonl"
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run the ingest step first (make chunks)")
    chunks = load_chunks(path)
    search = tools.bm25_searcher(chunks) if args.retriever == "bm25" else full_searcher(chunks)
    build_server(chunks, search, Defences.parse(args.defences)).run(transport="stdio")


if __name__ == "__main__":
    main()
