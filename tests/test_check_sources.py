import json
import shutil

import httpx
import pytest
import yaml

from studybot import check_sources as cs
from studybot.ingest import DocConfig, Page

BASE = {"sha256": "a" * 64, "pages": 10, "empty_pages": 1, "broken_share": 0.0, "chunks": 100}


def by_name(checks):
    return {c.name.split(": ", 1)[-1]: c for c in checks}


def test_unchanged_document_passes_every_check():
    checks = cs.document_checks("doc", dict(BASE), BASE)
    assert all(c.ok for c in checks), [c for c in checks if not c.ok]


def test_new_version_fails_loudly():
    checks = by_name(cs.document_checks("doc", {**BASE, "sha256": "b" * 64}, BASE))
    assert not checks["unchanged"].ok and "NEW VERSION" in checks["unchanged"].detail


@pytest.mark.parametrize(
    "change, failing",
    [
        ({"pages": 11}, "page count"),
        ({"empty_pages": 2}, "no new empty pages"),
        ({"chunks": 85}, "chunk count"),
        ({"broken_share": 0.02}, "text is readable"),
    ],
)
def test_each_quality_problem_fails_its_own_check(change, failing):
    checks = by_name(cs.document_checks("doc", {**BASE, **change}, BASE))
    assert [name for name, c in checks.items() if not c.ok] == [failing]


def test_small_chunk_drift_is_tolerated():
    checks = by_name(cs.document_checks("doc", {**BASE, "chunks": 108}, BASE))
    assert checks["chunk count"].ok


def test_missing_baseline_fails():
    checks = cs.document_checks("doc", dict(BASE), None)
    assert any(not c.ok and "update-lock" in c.detail for c in checks)


def test_page_quality_counts_empty_pages_and_broken_glyphs():
    pages = [Page(1, "Die Regelstudienzeit beträgt vier Semester." * 3), Page(2, "  \n "),
             Page(3, "Text mit �� kaputten (cid:12) Zeichen")]  # fmt: skip
    q = cs.page_quality(pages)
    assert q["pages"] == 3 and q["empty_pages"] == 1
    assert 0 < q["broken_share"] < 1


def test_retrieval_allows_exactly_one_more_miss_of_forty():
    assert cs.retrieval_check("bm25", 0.525, 0.55).ok  # one question worse
    assert not cs.retrieval_check("bm25", 0.5, 0.55).ok  # two questions worse
    assert cs.retrieval_check("bm25", 0.6, 0.55).ok


def test_warning_check():
    assert cs.warning_check(2, 2).ok and not cs.warning_check(3, 2).ok
    assert not cs.warning_check(0, None).ok


def test_report_lists_failures_first_line():
    text = cs.report([cs.Check("a", True, "fine"), cs.Check("b", False, "broken")])
    assert "1 check(s) FAILED" in text and "| ❌ | b | broken |" in text


# ---------------------------------------------------------------- download


def fake_get(content, status=200):
    def get(url, **kwargs):
        return httpx.Response(status, content=content, request=httpx.Request("GET", url))

    return get


def doc_at(tmp_path, url="https://example.org/a.pdf"):
    return DocConfig("d", str(tmp_path / "raw" / "a.pdf"), "t", "t", "v", "regulation", url)


def test_download_writes_the_pdf(monkeypatch, tmp_path):
    monkeypatch.setattr(httpx, "get", fake_get(b"%PDF-1.7 ..."))
    doc = doc_at(tmp_path)
    assert cs.download(doc).ok
    assert (tmp_path / "raw" / "a.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize(
    "content, status, message",
    [(b"<html>moved</html>", 200, "did not return a PDF"), (b"", 404, "link moved")],
)
def test_download_failures_are_reported_not_raised(monkeypatch, tmp_path, content, status, message):
    monkeypatch.setattr(httpx, "get", fake_get(content, status))
    check = cs.download(doc_at(tmp_path))
    assert not check.ok and message in check.detail
    assert not (tmp_path / "raw" / "a.pdf").exists()


def test_download_needs_a_url(tmp_path):
    assert not cs.download(doc_at(tmp_path, url="")).ok


# ---------------------------------------------------------------- end to end on a synthetic PDF


@pytest.fixture
def project(tmp_path, monkeypatch, sample_pdf, doc):
    """A tiny project: one synthetic regulation, one dev question, one retrieval baseline."""
    from studybot.ingest import ChunkConfig, build_chunks, extract_pages

    pdf = tmp_path / "data" / "raw" / "fpo.pdf"
    pdf.parent.mkdir(parents=True)
    shutil.copy(sample_pdf, pdf)
    config = tmp_path / "ingest.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "chunking": {"max_words": 350, "min_words": 40},
                "documents": [{**doc.__dict__, "file": str(pdf), "url": ""}],
            }
        ),
        encoding="utf-8",
    )
    chunks, _ = build_chunks(extract_pages(pdf), doc, ChunkConfig(max_words=350, min_words=40))
    target = next(c for c in chunks if "vier Semestern" in c.text)
    question = {
        "qid": "q1", "pair_id": "q", "lang": "de", "answerable": True, "split": "dev",
        "question": "In wie vielen Semestern ist der Master zu studieren?",
        "gold_chunk_ids": [target.chunk_id],
        "evidence": [{"doc": doc.doc_id, "chunk_ids": [target.chunk_id]}],
    }  # fmt: skip
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(question) + "\n", encoding="utf-8")
    baseline = tmp_path / "bm25_dev.json"
    baseline.write_text(json.dumps({"overall": {"hit@5": 1.0}}), encoding="utf-8")
    monkeypatch.setitem(cs.RETRIEVAL_BASELINES, "bm25", str(baseline))
    lock = tmp_path / "sources.lock.json"

    def run(*extra):
        argv = ["--config", str(config), "--lock", str(lock), "--questions", str(questions)]
        return cs.main(argv + list(extra))

    return SimpleProject(run, lock, pdf)


class SimpleProject:
    def __init__(self, run, lock, pdf):
        self.run, self.lock, self.pdf = run, lock, pdf


def test_end_to_end_baseline_then_pass_then_detect_a_change(project, capsys):
    assert project.run() == 1  # no lock yet: fails and says how to create one
    assert "update-lock" in capsys.readouterr().out

    assert project.run("--update-lock") == 0
    lock = json.loads(project.lock.read_text())
    (entry,) = lock["documents"].values()
    assert entry["pages"] > 0 and entry["chunks"] > 0 and len(entry["sha256"]) == 64

    assert project.run() == 0  # same PDF: every check green, retrieval included
    out = capsys.readouterr().out
    assert "All checks passed" in out and "retrieval bm25" in out

    project.pdf.write_bytes(project.pdf.read_bytes() + b"\n% a new version\n")
    assert project.run() == 1
    assert "NEW VERSION" in capsys.readouterr().out


def test_report_goes_to_the_github_job_summary(project, monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    project.run("--update-lock")
    assert "StudyBot weekly source check" in summary.read_text()


def test_missing_pdf_fails(project):
    project.pdf.unlink()
    assert project.run() == 1
