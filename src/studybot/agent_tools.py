"""The four tools of the StudyBot agent, as plain Python functions (no MCP, no model here).

    search_regulations(query)   the StudyBot retriever: passages from the three official documents
    lookup_module(module)       one module of the module handbook: ECTS, person responsible, ...
    exam_deadlines(topic)       the time limits and periods that the regulations state
    compute_credits(modules)    ECTS total of passed modules, and what is still missing

Why plain functions: they are tested without a language model and without the MCP protocol. The
MCP server (mcp_server.py) only wraps them, and the agent (agent.py) only calls them through MCP.

All four tools are read-only. Facts come from the documents, never from this file's own opinion:
every entry of DEADLINES carries a verbatim sentence fragment of its source, and a test checks
that the fragment really occurs in the source passage.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from studybot.ingest import Chunk
from studybot.retrieval import BM25Index, words

# a search function: (query, how many) -> the best chunks, best first
Searcher = Callable[[str, int], list[Chunk]]

TOTAL_ECTS = 120  # StuFPO Anhang 1: 120 ECTS including the thesis
THESIS_ADMISSION_ECTS = 60  # StuFPO § 35 (5)

# ---------------------------------------------------------------- search_regulations


def bm25_searcher(chunks: Sequence[Chunk]) -> Searcher:
    """Keyword search only. Needs no model download, so tests and CI use it."""
    index = BM25Index(chunks)
    by_id = {c.chunk_id: c for c in chunks}

    def search(query: str, k: int) -> list[Chunk]:
        return [by_id[cid] for cid, _ in index.search(query, k)]

    return search


def search_regulations(search: Searcher, query: str, top_k: int = 4, max_chars: int = 900) -> str:
    """Passages of the official documents for `query`, best first, with where they come from.
    Long passages are cut: a small local model has a short memory; it can search again."""
    top_k = max(1, min(int(top_k), 8))
    hits = search(query, top_k)
    if not hits:
        return "No passage found."
    parts = []
    for i, c in enumerate(hits, start=1):
        pages = (
            f"p. {c.page_start}"
            if c.page_start == c.page_end
            else f"pp. {c.page_start}-{c.page_end}"
        )
        text = c.text if len(c.text) <= max_chars else c.text[:max_chars].rstrip() + " [...]"
        parts.append(f"[{i}] {c.header}, {pages} (id {c.chunk_id})\n{text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- lookup_module


@dataclass
class Module:
    code: str
    name: str
    ects: int | None
    responsible: str | None
    frequency: str | None
    language: str | None
    exam: str | None
    prerequisites: str | None
    chunk_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "ects": self.ects,
            "responsible": self.responsible,
            "frequency": self.frequency,
            "language": self.language,
            "exam": self.exam,
            "prerequisites": self.prerequisites,
            "source_chunks": self.chunk_ids,
        }


def _first(pattern: str, text: str, limit: int = 120) -> str | None:
    m = re.search(pattern, text)
    if not m:
        return None
    value = re.sub(r"\s+", " ", m.group(1)).strip(" .;,")
    return value[:limit] or None


def parse_modules(chunks: Sequence[Chunk]) -> dict[str, Module]:
    """Module records, read out of the module handbook chunks ('Modul AISE-UL' and so on).
    Every field is copied from the handbook text; a field that is not found stays None."""
    groups: dict[str, list[Chunk]] = {}
    for c in chunks:
        if c.doc_id.startswith("mhb") and c.section.startswith("Modul "):
            groups.setdefault(c.section, []).append(c)
    modules: dict[str, Module] = {}
    for section, parts in groups.items():
        code = section.removeprefix("Modul ").strip()
        text = "\n".join(p.text for p in parts)
        ects = re.search(r"(\d+)\s*ECTS", parts[0].text)
        modules[code.casefold()] = Module(
            code=code,
            name=parts[0].section_title,
            ects=int(ects.group(1)) if ects else None,
            responsible=_first(r"[Pp]ersons? responsible for (?:the )?module:\s*([^\n]+)", text),
            frequency=_first(r"Frequency:\s*([^\n]+?)(?:\s+Recommended semester|\n|$)", text, 60),
            language=_first(r"Language:\s*([^\n]+?)(?:\s+Frequency|\n|$)", text, 40),
            exam=_first(r"Examination\s+([^\n]+)", text, 100),
            prerequisites=_first(
                r"prerequisites for the module:\s*([^\n]+?)(?:\s+Recommended|\n|$)", text, 160
            ),
            chunk_ids=[p.chunk_id for p in parts],
        )
    return modules


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-zäöüß]+", "", text.casefold())


def find_modules(modules: dict[str, Module], query: str, limit: int = 3) -> list[Module]:
    """Modules that match a code ('NLProc-EA-M', also without '-M') or words of the name."""
    q = _norm(query)
    if not q:
        return []
    exact = [m for m in modules.values() if _norm(m.code) == q]
    if exact:
        return exact
    scored: list[tuple[float, Module]] = []
    q_words = set(words(query)) - {"module", "modul", "the", "das", "der", "die"}
    for m in modules.values():
        code = _norm(m.code)
        score = 0.0
        if q in code or (len(code) > 3 and code in q):
            score += 3
        name_words = set(words(m.name))
        if q_words:
            hit = len(q_words & name_words)
            # share of the query found, plus a small bonus for a short, exact name
            score += (hit / len(q_words) * 2 + hit / len(name_words)) if hit else 0
        if score > 0:
            scored.append((score, m))
    scored.sort(key=lambda s: (-s[0], s[1].code))
    return [m for _, m in scored[:limit]]


def lookup_module(modules: dict[str, Module], module: str) -> str:
    found = find_modules(modules, module)
    if not found:
        return json.dumps(
            {"error": f"no module matches '{module}'", "hint": "use the code or words of the name"}
        )
    if len(found) > 1 and _norm(found[0].code) != _norm(module):
        note = "several matches; the first is the best"
        top = [m.as_dict() for m in found]
        return json.dumps({"matches": top, "note": note}, ensure_ascii=False)
    return json.dumps(found[0].as_dict(), ensure_ascii=False)


# ---------------------------------------------------------------- exam_deadlines


@dataclass(frozen=True)
class Deadline:
    key: str
    keywords: tuple[str, ...]  # English and German words that point to this rule
    rule: str  # the rule in plain English
    source: str  # where it is written
    chunk_id: str
    span: str  # verbatim fragment of the source passage (checked by a test)


DEADLINES: tuple[Deadline, ...] = (
    Deadline(
        "thesis_period",
        ("thesis", "masterarbeit", "processing", "bearbeitungszeit", "write", "months"),
        "The master's thesis is written within a processing time of six months, followed by "
        "a colloquium of 20 to 60 minutes.",
        "StuFPO ISSS, Anhang 1 (Modulgruppe A4)",
        "stufpo-isss-2024:anhang1:2",
        "Bearbeitungszeit von sechs Monaten",
    ),
    Deadline(
        "thesis_topic_return",
        ("thesis", "masterarbeit", "topic", "thema", "return", "zurückgeben", "give back"),
        "The thesis topic can be returned only once, for good reasons and with the consent of the "
        "examination board, within four weeks after it was issued.",
        "APO WiAI § 16 (2)",
        "apo-wiai-2026:par16:0",
        "innerhalb von vier Wochen nach Ausgabe des Themas zurückgegeben werden",
    ),
    Deadline(
        "thesis_extension",
        ("thesis", "masterarbeit", "extend", "extension", "verlängern", "verlängerung"),
        "On written request and for good reasons the examination board can extend the thesis "
        "period by at most one month.",
        "APO WiAI § 16 (3)",
        "apo-wiai-2026:par16:0",
        "um höchstens einen Monat verlängert werden",
    ),
    Deadline(
        "thesis_illness",
        ("thesis", "masterarbeit", "ill", "illness", "sick", "krank", "erkrankung", "attest"),
        "With a medical certificate and on written request, the thesis period can be interrupted "
        "for at most six weeks because of illness.",
        "APO WiAI § 16 (3)",
        "apo-wiai-2026:par16:0",
        "Fristablauf um höchstens sechs Wochen unterbrochen werden",
    ),
    Deadline(
        "thesis_late",
        ("thesis", "masterarbeit", "late", "submit", "submission", "abgabe", "fristgerecht"),
        "A thesis that is not handed in on time counts as 'nicht ausreichend' (5,0). With postal "
        "delivery the postmark date counts.",
        "APO WiAI § 17 (2)",
        "apo-wiai-2026:par17:0",
        "nicht fristgerecht abgeliefert",
    ),
    Deadline(
        "thesis_fail_notice",
        (
            "thesis",
            "masterarbeit",
            "5.0",
            "fail",
            "failed",
            "nicht ausreichend",
            "notified",
            "told",
        ),
        "If a thesis handed in on time is to be graded 'nicht ausreichend' (5,0), the candidate "
        "must be told in writing within four months after the day of submission.",
        "APO WiAI § 17 (3)",
        "apo-wiai-2026:par17:0",
        "spätestens vier Monate nach dem Tag der Abgabe schriftlich mitzuteilen",
    ),
    Deadline(
        "thesis_grading",
        ("thesis", "masterarbeit", "grading", "graded", "beurteilung", "bewertung", "assessment"),
        "If the thesis is the last examination, the assessment should be done within four months "
        "after submission.",
        "APO WiAI § 17 (4)",
        "apo-wiai-2026:par17:0",
        "innerhalb von vier Monaten nach Abgabe erfolgen",
    ),
    Deadline(
        "exam_dates_announced",
        ("exam dates", "klausurtermine", "announced", "bekanntgabe", "klausur", "before", "vor"),
        "The dates of written exams and the examiners are published at least one month before the "
        "examinations begin.",
        "APO WiAI § 13 (1)",
        "apo-wiai-2026:par13:0",
        "spätestens einen Monat vor Beginn der Prüfungen hochschulöffentlich",
    ),
    Deadline(
        "exam_registration",
        ("registration", "register", "anmeldung", "anmelden", "ausschlussfrist", "exam", "prüfung"),
        "The registration dates for written and oral exams are announced at the start of the "
        "lecture period of the exam semester, with a final deadline (Ausschlussfrist). The "
        "exact calendar dates are not in the regulations; they are published by the university.",
        "APO WiAI § 13 (2)",
        "apo-wiai-2026:par13:0",
        "Beginn der Vorlesungszeit des Prüfungssemesters unter Angabe einer Ausschlussfrist",
    ),
    Deadline(
        "exam_admission_deadline",
        ("meldefrist", "admission", "zulassung", "registration", "deadline", "semester"),
        "The registration deadlines (Meldefristen) for module exams are announced at the latest "
        "at the start of each semester.",
        "APO WiAI § 15 (1)",
        "apo-wiai-2026:par15:0",
        "spätestens zu Beginn des jeweiligen Semesters hochschulöffentlich bekannt gegeben",
    ),
    Deadline(
        "term_paper_period",
        ("term paper", "hausarbeit", "paper", "written assignment", "processing"),
        "The processing time of a written term paper (schriftliche Hausarbeit) is at least one "
        "week and at most four months.",
        "APO WiAI § 9 (3)",
        "apo-wiai-2026:par9:2",
        "mindestens 1 Woche und höchstens 4 Monate",
    ),
    Deadline(
        "pregnancy_request",
        ("pregnant", "pregnancy", "schwanger", "nachteilsausgleich", "disadvantage"),
        "For the compensation of disadvantages during pregnancy, the request must reach the exam "
        "office at least four weeks before the exam date, with a medical certificate.",
        "APO WiAI § 24",
        "apo-wiai-2026:par24:0",
        "spätestens vier Wochen vor dem Klausurtermin",
    ),
)


def exam_deadlines(topic: str, limit: int = 3) -> str:
    """The time limits that match `topic`. Several rules can match; the best come first."""
    q = topic.casefold()
    q_words = set(words(topic))
    scored = []
    for d in DEADLINES:
        score = sum(1 for k in d.keywords if k in q or (" " not in k and k in q_words))
        if score:
            scored.append((score, d))
    scored.sort(key=lambda s: -s[0])
    chosen = [d for _, d in scored[:limit]] or list(DEADLINES)
    return json.dumps(
        {
            "rules": [{"rule": d.rule, "source": d.source, "chunk": d.chunk_id} for d in chosen],
            "note": "Exact calendar dates (this semester's exam and registration days) are not "
            "in the regulations; the university publishes them.",
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------- compute_credits


def compute_credits(modules: dict[str, Module], passed: Sequence[str]) -> str:
    """ECTS of the passed modules, what is missing to 120, and whether the 60 ECTS needed to be
    admitted to the master's thesis are reached. Does not check the rules of the module groups."""
    counted: dict[str, Module] = {}
    unknown: list[str] = []
    for name in passed:
        found = find_modules(modules, name, limit=1)
        if found:
            counted.setdefault(found[0].code, found[0])
        else:
            unknown.append(name)
    total = sum(m.ects or 0 for m in counted.values())
    return json.dumps(
        {
            "modules": [{"code": m.code, "ects": m.ects} for m in counted.values()],
            "unknown": unknown,
            "total_ects": total,
            "remaining_to_120": max(TOTAL_ECTS - total, 0),
            "thesis_admission": {
                "needed": THESIS_ADMISSION_ECTS,
                "reached": total >= THESIS_ADMISSION_ECTS,
            },
            "note": "The degree needs 120 ECTS including the 30 ECTS thesis. Assumes every listed "
            "module is passed; the minimum and maximum of each module group are not checked.",
        },
        ensure_ascii=False,
    )
