from types import SimpleNamespace

from studybot import telemetry


class FakeObservation:
    def __init__(self, log, name, **kwargs):
        self.log, self.name = log, name
        log.append(("start", name, kwargs))

    def start_observation(self, name, **kwargs):
        return FakeObservation(self.log, name, **kwargs)

    def update(self, **kwargs):
        self.log.append(("update", self.name, kwargs))

    def end(self, **kwargs):
        self.log.append(("end", self.name, kwargs))


class FakeLangfuse:
    def __init__(self, fail=False):
        self.log, self.scores, self.flushed, self.fail = [], [], 0, fail

    def start_observation(self, name, **kwargs):
        if self.fail:
            raise ConnectionError("langfuse down")
        return FakeObservation(self.log, name, **kwargs)

    def create_score(self, **kwargs):
        if self.fail:
            raise ConnectionError("langfuse down")
        self.scores.append(kwargs)

    def flush(self):
        if self.fail:
            raise ConnectionError("langfuse down")
        self.flushed += 1


RESULT = SimpleNamespace(
    answerable=True, text="Vier Semester [C1].", citations=["reg:1"], error=None,
    context_ids=["reg:1", "reg:2"], raw='{"answerable": true}',
    usage={"input": 900, "output": 40}, timings={"retrieve": 0.4, "generate": 1.2},
)  # fmt: skip


def test_question_ids_are_trace_ids():
    a, b = telemetry.new_question_id(), telemetry.new_question_id()
    assert len(a) == 32 and a != b and a == a.lower() and int(a, 16) >= 0


def test_trace_has_retrieval_and_generation_with_tokens_and_times():
    fake = FakeLangfuse()
    telemetry.LangfuseTracer(fake).record_ask("f" * 32, "Wie lange?", RESULT, "gemini-x")
    starts = {name: kw for event, name, kw in fake.log if event == "start"}
    assert starts["ask"]["trace_context"] == {"trace_id": "f" * 32}
    assert starts["ask"]["input"] == {"question": "Wie lange?"}
    assert starts["retrieve"]["as_type"] == "retriever"
    assert starts["retrieve"]["output"] == {"chunk_ids": ["reg:1", "reg:2"]}
    gen = starts["generate"]
    assert gen["as_type"] == "generation" and gen["model"] == "gemini-x"
    assert gen["usage_details"] == {"input": 900, "output": 40}
    assert gen["metadata"] == {"seconds": 1.2}
    update = next(kw for event, name, kw in fake.log if event == "update" and name == "ask")
    assert update["output"]["citations"] == ["reg:1"]
    assert sum(1 for event, *_ in fake.log if event == "end") == 3  # every observation ended


def test_feedback_becomes_a_score_that_a_second_vote_replaces():
    fake = FakeLangfuse()
    tracer = telemetry.LangfuseTracer(fake)
    tracer.record_feedback("e" * 32, True, None)
    tracer.record_feedback("e" * 32, False, "wrong")
    assert [s["value"] for s in fake.scores] == [1, 0]
    assert {s["score_id"] for s in fake.scores} == {"e" * 32 + "-feedback"}
    assert fake.scores[1]["trace_id"] == "e" * 32 and fake.scores[1]["comment"] == "wrong"
    assert fake.scores[0]["name"] == telemetry.FEEDBACK_SCORE


def test_langfuse_failures_never_raise():
    tracer = telemetry.LangfuseTracer(FakeLangfuse(fail=True))
    tracer.record_ask("d" * 32, "q", RESULT, "m")
    tracer.record_feedback("d" * 32, True, None)
    tracer.flush()  # no exception


def test_tracing_is_off_without_both_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    assert telemetry.make_tracer().enabled is False


def test_missing_package_falls_back_to_no_tracing(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")

    def broken(*args, **kwargs):
        raise ImportError("no langfuse")

    monkeypatch.setattr(telemetry.LangfuseTracer, "__init__", broken)
    assert telemetry.make_tracer().enabled is False


def test_feedback_log_line_has_no_personal_fields():
    import json

    line = json.loads(telemetry.feedback_record("a" * 32, False, "Seite falsch"))
    assert set(line) == {"event", "question_id", "rating", "comment"}
    assert line["rating"] == "down" and line["comment"] == "Seite falsch"


def test_spans_get_their_real_durations_through_the_end_time(monkeypatch):
    monkeypatch.setattr(telemetry, "_now_ns", lambda: 1_000)
    fake = FakeLangfuse()
    telemetry.LangfuseTracer(fake).record_ask("f" * 32, "q", RESULT, "m", elapsed=1.9)
    ends = {name: kw["end_time"] - 1_000 for event, name, kw in fake.log if event == "end"}
    assert ends == {"retrieve": 400_000_000, "generate": 1_200_000_000, "ask": 1_900_000_000}


def test_total_duration_falls_back_to_the_sum_of_the_steps(monkeypatch):
    monkeypatch.setattr(telemetry, "_now_ns", lambda: 0)
    fake = FakeLangfuse()
    telemetry.LangfuseTracer(fake).record_ask("f" * 32, "q", RESULT, "m")
    (root_end,) = [
        kw["end_time"] for event, name, kw in fake.log if event == "end" and name == "ask"
    ]
    assert root_end == 1_600_000_000
