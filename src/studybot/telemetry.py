"""Tracing and user feedback for the service.

Every /ask call becomes one trace with a random id (the `question_id` the API returns). A trace
holds the question, the answer, the retrieved passages, the time of each step and the tokens
used. A thumbs up/down on the demo page becomes a score on that trace.

Traces go to Langfuse (https://langfuse.com, free cloud plan) when both keys are set:

    LANGFUSE_PUBLIC_KEY=pk-lf-...
    LANGFUSE_SECRET_KEY=sk-lf-...
    LANGFUSE_BASE_URL=https://cloud.langfuse.com      (EU region; the default)

Without the keys tracing is off and nothing leaves the process. Every feedback vote is also
written as one JSON line to the log (Cloud Logging on Cloud Run), so ratings are kept even when
Langfuse is off. Nothing about the visitor is stored: no IP address, no cookie, no account.

Tracing must never break an answer: every call into Langfuse is wrapped, and a failure is
logged and ignored.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Protocol

log = logging.getLogger("studybot")

FEEDBACK_SCORE = "user_feedback"  # name of the score in Langfuse: 1 = thumbs up, 0 = down


def _now_ns() -> int:
    return time.time_ns()


def _end_at(seconds: float | None) -> int:
    """End time (ns) that gives a span the given duration, since it is created just now."""
    return _now_ns() + int(max(seconds or 0.0, 0.0) * 1e9)


def new_question_id() -> str:
    """32 lowercase hex characters: the trace id format Langfuse (OpenTelemetry) expects."""
    return uuid.uuid4().hex


class Tracer(Protocol):
    enabled: bool

    def record_ask(
        self, question_id: str, question: str, result: Any, model: str, elapsed: float | None = None
    ) -> None: ...

    def record_feedback(self, question_id: str, positive: bool, comment: str | None) -> None: ...

    def flush(self) -> None: ...


class NullTracer:
    """Tracing off: does nothing."""

    enabled = False

    def record_ask(self, question_id, question, result, model, elapsed=None) -> None:
        pass

    def record_feedback(self, question_id, positive, comment) -> None:
        pass

    def flush(self) -> None:
        pass


class LangfuseTracer:
    """One trace per question: a root span `ask` with two children, `retrieve` (the passages the
    model saw) and `generate` (model, tokens).

    The spans are created after the answer exists (Langfuse cannot take a start time), so each
    gets its real duration through its end time: `ask` the whole request, the children their own
    step. All three start at the moment of recording, so the timeline shows overlapping bars and
    the trace start is later than the request start by about the latency. The durations, which
    are what latency statistics use, are right."""

    enabled = True

    def __init__(self, client: Any = None):
        if client is None:
            from langfuse import Langfuse  # optional dependency: pip install -e ".[obs]"

            client = Langfuse()  # reads the LANGFUSE_* variables
        self._client = client

    def record_ask(
        self, question_id: str, question: str, result: Any, model: str, elapsed: float | None = None
    ) -> None:
        try:
            timings = getattr(result, "timings", None) or {}
            usage = getattr(result, "usage", None) or {}
            root = self._client.start_observation(
                trace_context={"trace_id": question_id},
                name="ask",
                input={"question": question},
                metadata={"seconds": timings},
            )
            retrieve = root.start_observation(
                name="retrieve",
                as_type="retriever",
                input={"question": question},
                output={"chunk_ids": list(getattr(result, "context_ids", []) or [])},
                metadata={"seconds": timings.get("retrieve")},
            )
            retrieve.end(end_time=_end_at(timings.get("retrieve")))
            generate = root.start_observation(
                name="generate",
                as_type="generation",
                model=model,
                output=getattr(result, "raw", "") or getattr(result, "text", ""),
                usage_details={k: v for k, v in usage.items() if v},
                metadata={"seconds": timings.get("generate")},
            )
            generate.end(end_time=_end_at(timings.get("generate")))
            root.update(
                output={
                    "answerable": getattr(result, "answerable", None),
                    "answer": getattr(result, "text", ""),
                    "citations": list(getattr(result, "citations", []) or []),
                    "error": getattr(result, "error", None),
                },
            )
            root.end(end_time=_end_at(elapsed if elapsed is not None else sum(timings.values())))
        except Exception as error:  # never let tracing break an answer
            log.warning("tracing failed: %s", error)

    def record_feedback(self, question_id: str, positive: bool, comment: str | None) -> None:
        try:
            self._client.create_score(
                name=FEEDBACK_SCORE,
                value=1 if positive else 0,
                trace_id=question_id,
                score_id=f"{question_id}-feedback",  # same id: a changed vote replaces the old one
                data_type="NUMERIC",
                comment=comment or None,
            )
        except Exception as error:
            log.warning("feedback upload failed: %s", error)

    def flush(self) -> None:
        """Send what is queued. Called after the response is sent: Cloud Run may freeze the
        process between requests, so the background exporter cannot be relied on."""
        try:
            self._client.flush()
        except Exception as error:
            log.warning("tracing flush failed: %s", error)


def make_tracer() -> Tracer:
    """Langfuse when both keys are set (and the package is installed), otherwise off."""
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return NullTracer()
    try:
        return LangfuseTracer()
    except Exception as error:  # e.g. the package is missing: run without tracing
        log.warning("Langfuse keys are set but tracing could not start: %s", error)
        return NullTracer()


def feedback_record(question_id: str, positive: bool, comment: str | None) -> str:
    """The JSON line written to the log for one vote (searchable in Cloud Logging by `event`)."""
    return json.dumps(
        {
            "event": "studybot_feedback",
            "question_id": question_id,
            "rating": "up" if positive else "down",
            "comment": comment or "",
        },
        ensure_ascii=False,
    )
