"""Local language model over Ollama's HTTP API.

There is no paid API in this project, so this is the only language model path.
It talks to a process on the user's own machine and costs nothing to call.

Two things matter more here than they would against a hosted model. Local models
are slow, so every call the agents make is cached by the hash of its inputs; and
local models drift from a requested shape more often, so structured output is
requested as a JSON schema and validated, with one corrective retry.

Uses only the standard library: adding an HTTP dependency to reach localhost
would be silly.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

DEFAULT_HOST = "http://localhost:11434"
# Small enough to run comfortably on a laptop, strong enough to hold a schema.
DEFAULT_MODEL = "qwen2.5:7b"


@dataclass
class Availability:
    """Whether a local model can actually be called, and if not, what to do."""

    ok: bool
    reason: str = ""
    models: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


class OllamaError(RuntimeError):
    pass


class OllamaLLM:
    """An `LLM` that runs on localhost."""

    name = "ollama"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        host: str = DEFAULT_HOST,
        timeout: float = 300.0,
        temperature: float = 0.1,
        num_ctx: int = 8192,
        max_repairs: int = 1,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.max_repairs = max_repairs
        self.calls = 0

    # -- availability ------------------------------------------------------

    def availability(self) -> Availability:
        """Ask before running a pipeline, so a missing model is a message.

        An unreachable host and a host with no model pulled are different
        problems with different fixes, so they are reported differently.
        """
        try:
            payload = self._get("/api/tags")
        except OllamaError as exc:
            return Availability(
                False,
                f"no Ollama at {self.host} ({exc}). Start it with: ollama serve",
            )

        names = [entry.get("name", "") for entry in payload.get("models", [])]
        if not names:
            return Availability(
                False,
                f"Ollama is running but has no models. Pull one with: ollama pull {self.model}",
                names,
            )
        if not any(name == self.model or name.startswith(f"{self.model}:") for name in names):
            return Availability(
                False,
                f"model {self.model!r} not pulled. Available: {', '.join(names)}. "
                f"Pull it with: ollama pull {self.model}",
                names,
            )
        return Availability(True, f"{self.model} ready", names)

    # -- completion --------------------------------------------------------

    def complete(
        self, *, system: str, user: str, schema: type[BaseModel] | None = None
    ) -> Any:
        """Return a validated model instance when `schema` is given, else text."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
        }
        if schema is not None:
            body["format"] = schema.model_json_schema()

        content = self._chat(body)
        if schema is None:
            return content

        for attempt in range(self.max_repairs + 1):
            try:
                return schema.model_validate_json(content)
            except (ValidationError, ValueError) as exc:
                if attempt == self.max_repairs:
                    raise OllamaError(
                        f"{self.model} did not produce valid {schema.__name__}: {exc}"
                    ) from exc
                # Show the model its own output and the complaint. Local models
                # usually fix a shape error when they can see it.
                messages.append({"role": "assistant", "content": content})
                messages.append({
                    "role": "user",
                    "content": (
                        "That did not match the required schema. Error:\n"
                        f"{exc}\n\nReturn only corrected JSON."
                    ),
                })
                body["messages"] = messages
                content = self._chat(body)
        raise OllamaError("unreachable")

    def _chat(self, body: dict[str, Any]) -> str:
        self.calls += 1
        payload = self._post("/api/chat", body)
        message = payload.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaError(f"empty response from {self.model}")
        return content.strip()

    # -- transport ---------------------------------------------------------

    def _get(self, path: str) -> dict[str, Any]:
        return self._request(urllib.request.Request(f"{self.host}{path}", method="GET"))

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.host}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._request(request)

    def _request(self, request: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise OllamaError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(str(exc.reason)) from exc
        except TimeoutError as exc:
            raise OllamaError(f"timed out after {self.timeout}s") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"malformed JSON from {self.host}: {exc}") from exc


def resolve_llm(
    model: str = DEFAULT_MODEL, *, host: str = DEFAULT_HOST, **kwargs: Any
) -> tuple[OllamaLLM | None, str]:
    """Return a usable local model, or None plus the reason it is unusable.

    Callers fall back to the rule-based baseline on None. A missing model
    degrades the output; it never stops the run.
    """
    client = OllamaLLM(model, host=host, **kwargs)
    status = client.availability()
    return (client, status.reason) if status.ok else (None, status.reason)
