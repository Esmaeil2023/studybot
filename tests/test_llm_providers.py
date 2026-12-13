import json

import httpx
import pytest

from studybot import answer as ans


def make(monkeypatch, handler, **env):
    for key in ("STUDYBOT_PROVIDER", "STUDYBOT_LLM", "STUDYBOT_LLM_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDYBOT_LLM_BASE_URL", "http://provider.test/v1/")
    monkeypatch.setattr(ans, "load_env", lambda *a, **k: None)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    llm = ans.OpenAICompatLLM("some-model", tool=ans.ANSWER_TOOL)
    llm._client = httpx.Client(transport=httpx.MockTransport(handler))
    return llm


def test_tool_call_arguments_are_returned_as_json(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        call = {"function": {"name": "answer", "arguments": '{"answerable": false}'}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})

    llm = make(monkeypatch, handler, STUDYBOT_LLM_API_KEY="k1")
    assert llm.complete("sys", "usr") == '{"answerable": false}'
    assert seen["url"] == "http://provider.test/v1/chat/completions"
    assert seen["auth"] == "Bearer k1"
    assert seen["body"]["tool_choice"]["function"]["name"] == "answer"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}


def test_plain_text_reply_is_the_fallback_and_no_key_sends_no_header(monkeypatch):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    llm = make(monkeypatch, handler)
    assert llm.complete("s", "u") == "{}"
    assert seen["auth"] is None


def test_http_errors_are_raised(monkeypatch):
    llm = make(monkeypatch, lambda request: httpx.Response(500, json={}))
    with pytest.raises(httpx.HTTPStatusError):
        llm.complete("s", "u")


def test_make_llm_picks_the_provider(monkeypatch):
    monkeypatch.setattr(ans, "load_env", lambda *a, **k: None)
    monkeypatch.setattr(ans, "AnthropicLLM", lambda model, **kw: ("anthropic", model))
    monkeypatch.delenv("STUDYBOT_LLM", raising=False)
    monkeypatch.delenv("STUDYBOT_PROVIDER", raising=False)
    assert ans.make_llm() == ("anthropic", ans.DEFAULT_MODEL)
    monkeypatch.setenv("STUDYBOT_PROVIDER", "openai")
    monkeypatch.setenv("STUDYBOT_LLM_BASE_URL", "http://x/v1")
    monkeypatch.setenv("STUDYBOT_LLM", "gemini-x")
    llm = ans.make_llm()
    assert isinstance(llm, ans.OpenAICompatLLM) and llm.name == "gemini-x"


def test_rate_limit_is_retried(monkeypatch):
    monkeypatch.setattr(ans.time, "sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, json={})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    assert make(monkeypatch, handler).complete("s", "u") == "ok"
    assert len(calls) == 3


def test_timeout_is_retried_and_reasoning_effort_is_sent(monkeypatch):
    monkeypatch.setattr(ans.time, "sleep", lambda s: None)
    monkeypatch.setenv("STUDYBOT_LLM_REASONING", "low")
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    assert make(monkeypatch, handler).complete("s", "u") == "ok"
    assert len(calls) == 2 and calls[0]["reasoning_effort"] == "low"


def test_attempts_can_be_limited(monkeypatch):
    monkeypatch.setattr(ans.time, "sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={})

    llm = make(monkeypatch, handler, STUDYBOT_LLM_ATTEMPTS="3")
    with pytest.raises(httpx.HTTPStatusError):
        llm.complete("s", "u")
    assert len(calls) == 3


def test_token_usage_is_read_from_the_reply(monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 812, "completion_tokens": 37},
            },
        )

    llm = make(monkeypatch, handler)
    llm.complete("s", "u")
    assert llm.last_usage == {"input": 812, "output": 37}


def test_local_server_mode_sends_no_tool_and_can_force_json(monkeypatch):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    make(monkeypatch, handler).complete("s", "u")
    assert "tools" in sent[0] and "response_format" not in sent[0]

    env = {"STUDYBOT_LLM_TOOLS": "off", "STUDYBOT_LLM_JSON": "on"}
    make(monkeypatch, handler, **env).complete("s", "u")
    assert "tools" not in sent[1] and "tool_choice" not in sent[1]
    assert sent[1]["response_format"] == {"type": "json_object"}
