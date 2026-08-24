"""The Ollama client, exercised against a stub that speaks Ollama's API.

A stub keeps the contract honest without needing a model pulled: request shape,
schema enforcement, the repair retry, and every failure mode are all checkable.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from bookreel.providers.ollama import OllamaError, OllamaLLM, resolve_llm


class Person(BaseModel):
    name: str
    age: int


class _Stub:
    """Records what the client sent and replies with queued responses."""

    def __init__(self, replies, models=("qwen2.5:7b",)):
        self.replies = list(replies)
        self.models = list(models)
        self.requests = []
        self.status = 200


@pytest.fixture
def stub():
    state = _Stub(replies=[])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json.dumps({"models": [{"name": n} for n in state.models]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            state.requests.append(json.loads(self.rfile.read(length)))
            if state.status != 200:
                self.send_response(state.status)
                self.end_headers()
                self.wfile.write(b"upstream exploded")
                return
            reply = state.replies.pop(0) if state.replies else ""
            body = json.dumps({"message": {"role": "assistant", "content": reply}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.host = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def _client(stub, **kwargs):
    return OllamaLLM("qwen2.5:7b", host=stub.host, timeout=5, **kwargs)


class TestAvailability:
    def test_reports_ready_when_the_model_is_pulled(self, stub):
        status = _client(stub).availability()
        assert status.ok and "ready" in status.reason

    def test_no_models_names_the_pull_command(self, stub):
        stub.models = []
        status = _client(stub).availability()
        assert not status.ok
        assert "ollama pull qwen2.5:7b" in status.reason

    def test_wrong_model_lists_what_is_there(self, stub):
        stub.models = ["llama3.1:8b"]
        status = _client(stub).availability()
        assert not status.ok
        assert "llama3.1:8b" in status.reason

    def test_a_tagged_variant_counts_as_the_model(self, stub):
        stub.models = ["qwen2.5:7b"]
        assert _client(stub).availability().ok

    def test_unreachable_host_says_how_to_start_it(self):
        status = OllamaLLM(host="http://127.0.0.1:59999", timeout=2).availability()
        assert not status.ok
        assert "ollama serve" in status.reason


class TestStructuredOutput:
    def test_schema_is_sent_and_the_result_is_validated(self, stub):
        stub.replies = ['{"name": "Elena", "age": 34}']
        person = _client(stub).complete(system="s", user="u", schema=Person)

        assert isinstance(person, Person) and person.name == "Elena"
        sent = stub.requests[0]
        assert sent["format"]["properties"]["age"]["type"] == "integer"
        assert sent["stream"] is False
        assert sent["messages"][0]["role"] == "system"

    def test_plain_text_when_no_schema_is_given(self, stub):
        stub.replies = ["just words"]
        assert _client(stub).complete(system="s", user="u") == "just words"
        assert "format" not in stub.requests[0]

    def test_a_bad_shape_gets_one_corrective_retry(self, stub):
        stub.replies = ['{"name": "Elena"}', '{"name": "Elena", "age": 34}']
        person = _client(stub).complete(system="s", user="u", schema=Person)

        assert person.age == 34
        assert len(stub.requests) == 2
        repair = stub.requests[1]["messages"]
        assert repair[-2]["role"] == "assistant", "the model must see its own output"
        assert "did not match" in repair[-1]["content"]

    def test_giving_up_after_the_repair_is_an_explicit_error(self, stub):
        stub.replies = ['{"nope": 1}', '{"still": "wrong"}']
        with pytest.raises(OllamaError, match="did not produce valid Person"):
            _client(stub).complete(system="s", user="u", schema=Person)

    def test_repair_budget_is_configurable(self, stub):
        stub.replies = ["{}"] * 5
        with pytest.raises(OllamaError):
            _client(stub, max_repairs=3).complete(system="s", user="u", schema=Person)
        assert len(stub.requests) == 4


class TestFailureModes:
    def test_empty_content_is_an_error_not_an_empty_answer(self, stub):
        stub.replies = ["   "]
        with pytest.raises(OllamaError, match="empty response"):
            _client(stub).complete(system="s", user="u")

    def test_http_errors_carry_the_body(self, stub):
        stub.status = 500
        with pytest.raises(OllamaError, match="HTTP 500"):
            _client(stub).complete(system="s", user="u")

    def test_calls_are_counted(self, stub):
        stub.replies = ["a", "b"]
        client = _client(stub)
        client.complete(system="s", user="u")
        client.complete(system="s", user="u")
        assert client.calls == 2


class TestResolve:
    def test_returns_a_client_when_usable(self, stub):
        llm, reason = resolve_llm("qwen2.5:7b", host=stub.host, timeout=5)
        assert llm is not None and "ready" in reason

    def test_returns_none_and_a_reason_when_not(self, stub):
        stub.models = []
        llm, reason = resolve_llm("qwen2.5:7b", host=stub.host, timeout=5)
        assert llm is None and "ollama pull" in reason
