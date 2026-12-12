"""Weekly check of the source documents: did a PDF change, and is the index still good?

    python -m studybot.check_sources --download            # what the weekly CI job runs
    python -m studybot.check_sources --download --full     # also the reranker (needs the models)
    python -m studybot.check_sources --update-lock         # accept the current PDFs as baseline

Steps, each one a check that passes or fails:

1. Download every PDF from the `url:` in configs/ingest.yaml (with --download).
2. Compare its SHA-256 with data/sources.lock.json. A changed hash means the university
   published a new version: someone has to read it, re-check the evaluation questions and
   redeploy. The check fails, on purpose.
3. Re-index: extract the pages and cut the chunks exactly like `make chunks`.
4. Data quality per document: same page count as the baseline, no new empty pages, almost no
   broken characters (U+FFFD, private-use glyphs, "(cid:NN)" leftovers), chunk count within
   10 % of the baseline, and no new inspector warnings.
5. Retrieval on the dev split with the new chunks: hit@5 may drop by at most one question
   compared with the committed results in results/ (BM25 always; with --full also the live
   system, dense + translation + reranker).

The test split is never used here: it stays locked for the reported numbers.
The exit code is 1 when any check fails, so the CI job turns red. A Markdown report is printed
and, inside GitHub Actions, written to the job summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from studybot.ingest import Chunk, DocConfig, Page, build_chunks, extract_pages, load_config

EMPTY_PAGE_CHARS = 20  # a page with less text than this counts as empty
MAX_BROKEN_SHARE = 0.005  # at most 0.5 % of the characters may be broken glyphs
MAX_CHUNK_CHANGE = 0.10  # chunk count may move by 10 % before the check fails
HIT_TOLERANCE = 0.026  # one question of 40 is 0.025: allow exactly one more miss
RETRIEVAL_BASELINES = {
    "bm25": "results/retrieval_bm25_dev.json",
    "rerank+translate": "results/retrieval_rerank+translate_dev.json",
}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    vs_baseline: bool = False  # a comparison with the lock file (moot when updating the lock)


# ---------------------------------------------------------------- measurements (pure)


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def broken_chars(text: str) -> int:
    """Characters that show the text layer is damaged: the replacement character, private-use
    glyphs (unmapped font symbols) and pdf-to-text '(cid:123)' placeholders."""
    count = sum(1 for ch in text if ch == "�" or 0xE000 <= ord(ch) <= 0xF8FF)
    return count + text.count("(cid:") * 8  # each placeholder stands for one lost character


def page_quality(pages: list[Page]) -> dict:
    total = sum(len(p.text) for p in pages)
    broken = sum(broken_chars(p.text) for p in pages)
    return {
        "pages": len(pages),
        "empty_pages": sum(1 for p in pages if len(p.text.strip()) < EMPTY_PAGE_CHARS),
        "broken_share": round(broken / total, 5) if total else 1.0,
    }


def document_checks(doc_id: str, current: dict, baseline: dict | None) -> list[Check]:
    """`current`: sha256, pages, empty_pages, broken_share, chunks. `baseline`: the lock entry."""
    checks = [
        Check(
            f"{doc_id}: text is readable",
            current["broken_share"] <= MAX_BROKEN_SHARE,
            f"{current['broken_share']:.2%} broken characters (limit {MAX_BROKEN_SHARE:.1%})",
        )
    ]
    if baseline is None:
        checks.append(
            Check(f"{doc_id}: baseline", False, "not in the lock file: --update-lock", True)
        )
        return checks
    same = current["sha256"] == baseline["sha256"]
    checks.append(
        Check(
            f"{doc_id}: unchanged",
            same,
            "same file as the baseline"
            if same
            else f"NEW VERSION (sha256 {current['sha256'][:12]}…, was {baseline['sha256'][:12]}…):"
            " read it, check the evaluation facts, then --update-lock and redeploy",
            vs_baseline=True,
        )
    )
    checks.append(
        Check(
            f"{doc_id}: page count",
            current["pages"] == baseline["pages"],
            f"{current['pages']} pages (baseline {baseline['pages']})",
            vs_baseline=True,
        )
    )
    checks.append(
        Check(
            f"{doc_id}: no new empty pages",
            current["empty_pages"] <= baseline["empty_pages"],
            f"{current['empty_pages']} empty (baseline {baseline['empty_pages']})",
            vs_baseline=True,
        )
    )
    change = abs(current["chunks"] - baseline["chunks"]) / max(baseline["chunks"], 1)
    checks.append(
        Check(
            f"{doc_id}: chunk count",
            change <= MAX_CHUNK_CHANGE,
            f"{current['chunks']} chunks (baseline {baseline['chunks']}, {change:+.0%} change)",
            vs_baseline=True,
        )
    )
    return checks


def warning_check(n_warnings: int, baseline: int | None) -> Check:
    if baseline is None:
        return Check("inspector warnings", False, f"{n_warnings} warnings, no baseline", True)
    return Check(
        "no new inspector warnings",
        n_warnings <= baseline,
        f"{n_warnings} warnings (baseline {baseline})",
        True,
    )


def retrieval_check(system: str, hit5: float, baseline: float) -> Check:
    return Check(
        f"retrieval {system}: dev hit@5",
        hit5 >= baseline - HIT_TOLERANCE,
        f"{hit5:.3f} (committed result {baseline:.3f}, at most one more miss allowed)",
    )


def report(checks: list[Check]) -> str:
    failed = [c for c in checks if not c.ok]
    head = "All checks passed." if not failed else f"**{len(failed)} check(s) FAILED.**"
    rows = [f"| {'✅' if c.ok else '❌'} | {c.name} | {c.detail} |" for c in checks]
    return "\n".join(
        ["## StudyBot weekly source check", "", head, "", "| | Check | Detail |", "|---|---|---|"]
        + rows
    )


# ---------------------------------------------------------------- side effects


def download(doc: DocConfig, timeout: float = 60.0) -> Check:
    """Fetch the PDF into doc.file. A moved link or an HTML error page fails the check."""
    import httpx

    if not doc.url:
        return Check(f"{doc.doc_id}: download", False, "no url: in configs/ingest.yaml")
    try:
        reply = httpx.get(
            doc.url,
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": "studybot-weekly-check (github.com/Esmaeil2023/studybot)"},
        )
        reply.raise_for_status()
    except httpx.HTTPError as error:
        return Check(f"{doc.doc_id}: download", False, f"{error} (link moved? see sources.md)")
    if not reply.content.startswith(b"%PDF"):
        return Check(f"{doc.doc_id}: download", False, "the link did not return a PDF")
    Path(doc.file).parent.mkdir(parents=True, exist_ok=True)
    Path(doc.file).write_bytes(reply.content)
    return Check(f"{doc.doc_id}: download", True, f"{len(reply.content) / 1e6:.1f} MB")


def evaluate_retrieval(chunks: list[Chunk], system: str, questions: str) -> float:
    """dev hit@5 of `system` ("bm25" or "rerank+translate") on the given chunks."""
    from studybot.eval_retrieval import Rankings, aggregate, build_search, evaluate
    from studybot.evalset import load_questions
    from studybot.translate import QueryTranslator

    args = SimpleNamespace(
        model="intfloat/multilingual-e5-base",
        reranker_model="BAAI/bge-reranker-v2-m3",
        cache_dir=os.environ.get("STUDYBOT_CACHE_DIR", "indexes"),
        candidates=20,
        rrf_k=60,
        bm25_weight=1.0,
    )
    rows = load_questions(questions, split="dev")
    expand = None
    if system == "rerank+translate":
        # cached translations only: the weekly job has no model key and must not call a model
        expand = QueryTranslator(None, "data/cache/query_translations.json")
    rankings = Rankings(chunks, args, need_dense=system != "bm25", expand=expand)
    records = evaluate(rows, build_search(system.split("+")[0], rankings, args))
    return aggregate(records)["hit@5"]


def run(args: argparse.Namespace) -> tuple[list[Check], dict]:
    cfg, docs = load_config(args.config)
    lock_path = Path(args.lock)
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    checks: list[Check] = []
    if args.download:
        checks += [download(doc) for doc in docs]
    missing = [d.file for d in docs if not Path(d.file).is_file()]
    if missing:
        checks.append(Check("PDFs present", False, f"missing: {missing}"))
        return checks, {}

    from studybot.inspect_chunks import find_warnings

    all_chunks: list[Chunk] = []
    new_lock: dict = {"documents": {}}
    for doc in docs:
        pages = extract_pages(Path(doc.file))
        chunks, _info = build_chunks(pages, doc, cfg)
        all_chunks += chunks
        current = {"sha256": sha256_of(doc.file), **page_quality(pages), "chunks": len(chunks)}
        new_lock["documents"][doc.doc_id] = current
        checks += document_checks(doc.doc_id, current, lock.get("documents", {}).get(doc.doc_id))
    warnings = find_warnings(all_chunks, cfg.max_words)
    new_lock["warnings"] = len(warnings)
    checks.append(warning_check(len(warnings), lock.get("warnings")))

    systems = ["bm25"] + (["rerank+translate"] if args.full else [])
    for system in systems:
        baseline = json.loads(Path(RETRIEVAL_BASELINES[system]).read_text(encoding="utf-8"))
        try:
            hit5 = evaluate_retrieval(all_chunks, system, args.questions)
        except KeyError as error:  # a dev question without a cached translation
            checks.append(Check(f"retrieval {system}", False, str(error)))
            continue
        checks.append(retrieval_check(system, hit5, baseline["overall"]["hit@5"]))
    return checks, new_lock


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Weekly check of the source PDFs and the index")
    parser.add_argument("--config", default="configs/ingest.yaml")
    parser.add_argument("--lock", default="data/sources.lock.json")
    parser.add_argument("--questions", default="data/eval/questions.jsonl")
    parser.add_argument("--download", action="store_true", help="fetch the PDFs first")
    parser.add_argument("--full", action="store_true", help="also check the reranker system")
    parser.add_argument(
        "--update-lock", action="store_true", help="accept the current PDFs as the new baseline"
    )
    args = parser.parse_args(argv)

    checks, new_lock = run(args)
    if args.update_lock and new_lock:
        Path(args.lock).write_text(json.dumps(new_lock, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.lock}: commit it together with any changes to data/eval/")
        checks = [c for c in checks if not c.vs_baseline]
    text = report(checks)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
