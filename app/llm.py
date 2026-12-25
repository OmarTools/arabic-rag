"""Local language model client: Ollama first, then any OpenAI-compatible server
(LM Studio, llama.cpp, vLLM). No cloud key is needed.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request

OLLAMA_CANDIDATES = [os.environ.get("RAG_OLLAMA_URL", "http://127.0.0.1:11434")]
OPENAI_CANDIDATES = [
    "http://127.0.0.1:1234/v1",  # LM Studio
    "http://127.0.0.1:8080/v1",  # llama.cpp server
    "http://127.0.0.1:8000/v1",
]

PREFERRED = ("qwen", "aya", "jais", "silma", "kashif", "gemma", "llama", "phi", "mistral")


def _request(url: str, payload: dict | None = None, timeout: float = 4.0, api_key: str | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data:
        request.add_header("Content-Type", "application/json")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class LLM:
    def __init__(self) -> None:
        self.kind: str | None = None
        self.base: str | None = None
        self.model: str | None = None
        self.api_key = os.environ.get("RAG_LLM_API_KEY") or None
        self._detected = False
        self._checked_at = 0.0
        self._lock = threading.Lock()
        self.error: str | None = None

    # -- detection ---------------------------------------------------------
    def _pick_model(self, names: list[str]) -> str | None:
        for prefix in PREFERRED:
            for name in names:
                if prefix in name.lower():
                    return name
        return names[0] if names else None

    def _wanted_model(self) -> str | None:
        """A model chosen by the user, from the environment or Settings."""
        name = (os.environ.get("RAG_LLM_MODEL") or "").strip()
        if name:
            return name
        try:
            from . import settings

            return settings.get().get("llm_model") or None
        except Exception:
            return None

    def _choose(self, names: list[str]) -> str | None:
        wanted = self._wanted_model()
        if wanted and wanted in names:
            return wanted
        return self._pick_model(names)

    def detect(self, force: bool = False) -> "LLM":
        with self._lock:
            # Retry every 15s while no model is running, so a model started
            # outside the app is picked up without a restart.
            if self._detected and not force and (self.ready or time.time() - self._checked_at < 15):
                return self
            self._detected = True
            self._checked_at = time.time()
            self.kind = self.base = self.model = None
            self.error = None

            explicit = os.environ.get("RAG_LLM_BASE_URL")
            bases = [explicit.rstrip("/")] if explicit else OLLAMA_CANDIDATES

            for base in bases:
                try:
                    tags = _request(f"{base}/api/tags", timeout=2.5)
                    names = [m.get("name", "") for m in tags.get("models", [])]
                    self.kind, self.base = "ollama", base
                    self.model = self._choose(names)
                    if self.model:
                        return self
                except Exception:
                    pass
                if explicit and explicit.endswith("/v1"):
                    pass

            bases = [explicit.rstrip("/")] if explicit else OPENAI_CANDIDATES
            for base in bases:
                if not base.endswith("/v1"):
                    base = base + "/v1"
                try:
                    listing = _request(f"{base}/models", timeout=2.5, api_key=self.api_key)
                    names = [m.get("id", "") for m in listing.get("data", [])]
                    self.kind, self.base = "openai", base
                    self.model = self._choose(names)
                    if self.model:
                        return self
                except Exception:
                    pass

            self.error = (
                "لا يوجد نموذج لغوي محلي. شغّل Ollama ثم: ollama pull qwen2.5:1.5b "
                "أو افتح LM Studio، لتحصل على أجوبة مكتوبة."
            )
            return self

    @property
    def ready(self) -> bool:
        return self.kind is not None and self.model is not None

    # -- generation --------------------------------------------------------
    def chat(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 800) -> str:
        return "".join(self.chat_stream(messages, temperature, max_tokens, stream=False))

    def chat_stream(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 800,
        stream: bool = True,
    ):
        """Yield answer pieces as the model writes them."""
        self.detect()
        if not self.ready:
            raise RuntimeError(self.error or "No local model is available.")

        options = {"temperature": temperature, "num_ctx": self._num_ctx(), "num_predict": max_tokens}
        if self._num_thread():
            options["num_thread"] = self._num_thread()
        gpu_layers = self._num_gpu()
        if gpu_layers is not None:
            options["num_gpu"] = gpu_layers

        if self.kind == "ollama":
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": stream,
                "options": options,
            }
            request = urllib.request.Request(
                f"{self.base}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=600) as response:
                if not stream:
                    data = json.loads(response.read().decode("utf-8"))
                    content = (data.get("message") or {}).get("content", "").strip()
                    if content:
                        yield content
                    return
                for raw in response:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("done"):
                        return
                    piece = (chunk.get("message") or {}).get("content") or ""
                    if piece:
                        yield piece
            return

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        request = urllib.request.Request(
            f"{self.base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(request, timeout=600) as response:
            if not stream:
                data = json.loads(response.read().decode("utf-8"))
                choices = data.get("choices") or []
                content = choices[0].get("message", {}).get("content", "") if choices else ""
                if content:
                    yield content
                return
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_text = line[5:].strip()
                if data_text == "[DONE]":
                    return
                try:
                    chunk = json.loads(data_text)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                piece = (choices[0].get("delta") or {}).get("content") if choices else ""
                if piece:
                    yield piece

    @staticmethod
    def _num_ctx() -> int:
        try:
            from . import settings

            return int(settings.get().get("num_ctx") or 4096)
        except Exception:
            return 4096

    @staticmethod
    def _num_thread() -> int:
        try:
            from . import settings

            return int(settings.get().get("num_thread") or 0)
        except Exception:
            return 0

    @staticmethod
    def _num_gpu() -> int | None:
        """0 sends every layer to the CPU. None lets Ollama use the GPU if it can."""
        try:
            from . import hardware

            return None if hardware.effective_device() == "gpu" else 0
        except Exception:
            return None

    def info(self) -> dict:
        self.detect()
        try:
            from . import hardware

            device = hardware.effective_device()
            gpu = hardware.status()["name"] if device == "gpu" else ""
        except Exception:
            device, gpu = "cpu", ""
        return {
            "ready": self.ready,
            "kind": self.kind,
            "model": self.model,
            "base": self.base,
            "error": self.error,
            "device": device,
            "gpu": gpu,
        }


_LLM: LLM | None = None


def get_llm() -> LLM:
    global _LLM
    if _LLM is None:
        _LLM = LLM()
    return _LLM
