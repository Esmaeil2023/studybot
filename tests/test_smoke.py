import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from studybot import smoke


class FakeStudyBot:
    """A tiny HTTP server that answers like StudyBot; `behaviour` decides each /ask reply."""

    def __init__(self, behaviour):
        calls = self.calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self.reply(200, {"status": "ok", "ready": True})

            def do_POST(self):
                question = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((question["question"], self.headers.get("X-API-Key")))
                status, body = behaviour(question["question"], len(calls))
                self.reply(status, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def correct(question, _n):
    answerable = "tuition" not in question
    cites = [{"chunk_id": "x"}] if answerable else []
    text = "Vier Fachsemester [C1]." if answerable else "Not in the documents."
    body = {"answerable": answerable, "answer": text, "citations": cites, "question_id": "a" * 32}
    return 200, body


@pytest.fixture
def bot(request):
    server = FakeStudyBot(request.param)
    yield server
    server.close()


@pytest.mark.parametrize("bot", [correct], indirect=True)
def test_all_pass_against_a_correct_service(bot, capsys):
    assert smoke.main(["--url", bot.url, "--api-key", "k", "--pause", "0"]) == 0
    assert "5/5 passed" in capsys.readouterr().out
    assert all(key == "k" for _, key in bot.calls)


def always_answers(question, n):
    status, body = correct(question, n)
    body.update(answerable=True, citations=[{"chunk_id": "x"}], answer="Something.")
    return status, body


@pytest.mark.parametrize("bot", [always_answers], indirect=True)
def test_answering_the_unanswerable_question_fails(bot, capsys):
    assert smoke.main(["--url", bot.url, "--pause", "0"]) == 1
    assert "answered a question the documents cannot answer" in capsys.readouterr().out


def flaky(question, n):
    return (502, {"detail": "model call failed"}) if n == 1 else correct(question, n)


@pytest.mark.parametrize("bot", [flaky], indirect=True)
def test_a_model_hiccup_is_retried(bot):
    assert smoke.main(["--url", bot.url, "--pause", "0"]) == 0
    assert len(bot.calls) == len(smoke.QUESTIONS) + 1


def test_check_reply_catches_missing_citations():
    reply = {"answerable": True, "answer": "x", "citations": [], "question_id": "a" * 32}
    assert smoke.check_reply(reply, True) == "answered without a citation"
    assert smoke.check_reply(None, True) == "reply is not a StudyBot answer"


def test_unreachable_service_fails_fast(capsys):
    assert smoke.main(["--url", "http://127.0.0.1:9", "--wait", "0"]) == 1
    assert "did not answer" in capsys.readouterr().out


def test_a_timeout_is_reported_as_a_failure_not_a_traceback(monkeypatch, capsys):
    monkeypatch.setattr(smoke, "wait_healthy", lambda *a, **k: True)

    def slow(url, data=None, headers=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(smoke.urllib.request, "urlopen", lambda req, timeout=0: slow(req))
    assert smoke.main(["--attempts", "1", "--pause", "0"]) == 1
    assert "FAIL" in capsys.readouterr().out
