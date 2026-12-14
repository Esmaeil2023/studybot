"""Smoke test against a running StudyBot: a few fixed questions over HTTP.

    python -m studybot.smoke --url http://localhost:8080

Used after `helm install` (locally and in CI) to show that the deployed service really answers:
it waits for /health, asks five dev questions (four answerable in German and English, one that
the documents cannot answer) and checks the shape of each reply. Standard library only, so it
runs without installing the project. Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

# (qid in data/eval/questions.jsonl, question, should it be answered?)
QUESTIONS = [
    (
        "f01-de",
        (
            "Wie viele Fachsemester beträgt die Regelstudienzeit im Masterstudiengang "
            "International Software Systems Science?"
        ),
        True,
    ),
    ("f17-en", "Which four study focus areas can you choose in the ISSS master's programme?", True),
    ("f21-de", "Wie viele Arbeitsstunden entsprechen einem ECTS-Punkt an der Fakultät WIAI?", True),
    (
        "f47-en",
        "In which language is the module Ubiquitous Systems (HCI-US-B) taught by default?",
        True,
    ),
    ("u01-en", "How high are the tuition fees for the ISSS master's programme?", False),
]

RETRY_STATUS = {429, 502, 503}  # rate limit, model API hiccup, still starting


def request(url: str, body: dict | None = None, api_key: str = "", timeout: float = 300):
    """GET (body None) or POST JSON; returns (status, parsed JSON or None)."""
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            raw = reply.read()
            return reply.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as error:
        return error.code, None
    except (urllib.error.URLError, OSError) as error:  # timeout, connection reset, pod gone
        print(f"      {type(error).__name__}: {error}")
        return 0, None


def wait_healthy(base: str, wait: float, pause: float = 5) -> bool:
    deadline = time.monotonic() + wait
    while True:
        try:
            status, data = request(f"{base}/health", timeout=10)
            if status == 200 and data and data.get("ready", True):
                return True
        except (urllib.error.URLError, OSError):
            pass  # port-forward not up yet, or the pod is still loading
        if time.monotonic() >= deadline:
            return False
        time.sleep(pause)


def check_reply(data: dict | None, should_answer: bool) -> str:
    """Empty string if the reply is right, else what is wrong."""
    if not data or not isinstance(data.get("question_id"), str):
        return "reply is not a StudyBot answer"
    if should_answer:
        if not data.get("answerable"):
            return "refused a question the documents answer"
        if not data.get("citations"):
            return "answered without a citation"
        if not data.get("answer", "").strip():
            return "empty answer"
    elif data.get("answerable"):
        return "answered a question the documents cannot answer"
    return ""


def ask(base: str, question: str, api_key: str, attempts: int, pause: float):
    status, data = 0, None
    for attempt in range(attempts):
        status, data = request(f"{base}/ask", {"question": question}, api_key)
        if status not in RETRY_STATUS:
            break
        if attempt < attempts - 1:
            time.sleep(pause * (attempt + 1))
    return status, data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask a running StudyBot five fixed questions")
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--wait", type=float, default=300, help="seconds to wait for /health")
    parser.add_argument("--api-key", default="", help="X-API-Key, if the service needs one")
    parser.add_argument("--attempts", type=int, default=3, help="tries per question on 429/5xx")
    parser.add_argument("--pause", type=float, default=10, help="seconds between tries")
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")

    if not wait_healthy(base, args.wait):
        print(f"FAIL  {base}/health did not answer within {args.wait:.0f} s")
        return 1
    print(f"ok    {base}/health")

    failures, seconds = 0, []
    for qid, question, should_answer in QUESTIONS:
        started = time.monotonic()
        status, data = ask(base, question, args.api_key, args.attempts, args.pause)
        seconds.append(time.monotonic() - started)
        problem = f"HTTP {status}" if status != 200 else check_reply(data, should_answer)
        failures += bool(problem)
        verdict = "answered" if data and data.get("answerable") else "refused"
        print(f"{'FAIL' if problem else 'ok':5} {qid}  {verdict:8} {seconds[-1]:5.1f} s  {problem}")

    print(
        f"\n{len(QUESTIONS) - failures}/{len(QUESTIONS)} passed, "
        f"median {statistics.median(seconds):.1f} s per question"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
