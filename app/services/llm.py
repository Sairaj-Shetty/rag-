"""Local LLM inference — no external AI APIs are used, ever.

Backends:
- ``llama_cpp``: the real production backend. Runs a quantized GGUF model
  (e.g. Qwen2.5-3B-Instruct) fully locally via llama.cpp. CPU by default;
  NVIDIA GPU offload is configured with ``LLM_N_GPU_LAYERS``. The model file
  is downloaded once at setup time — runtime inference never touches the
  network.
- ``extractive``: a deterministic, non-neural fallback used by automated
  tests / CI where model weights are unavailable. It answers by quoting the
  retrieved evidence, so the whole chat pipeline (retrieval -> grounding ->
  citations -> refusals -> history) can be verified without a model. It is
  clearly labelled and never used in production.

Both backends share one interface: given a rendered ``messages`` chat list
(system instruction + history + context/question) they return answer text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from app.config import Settings

if TYPE_CHECKING:  # circular-import-free type only
    from app.services.chat import Evidence


class LLMError(RuntimeError):
    """Raised when the LLM backend cannot load or generate."""


class BaseLLM:
    """Interface every backend implements."""

    backend_name: str

    def is_ready(self) -> bool:
        """True when generate() can be called (weights present / nothing needed)."""
        raise NotImplementedError

    def generate(self, messages: list[dict], evidence: list["Evidence"], max_tokens: int) -> str:
        raise NotImplementedError


class LlamaCppLLM(BaseLLM):
    """Real local generation with a quantized GGUF model via llama.cpp."""

    backend_name = "llama_cpp"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._llm = None  # loaded lazily, once per process

    def is_ready(self) -> bool:
        path = self._settings.llm_model_path
        return bool(path) and Path(path).is_file()

    def _load(self):
        if self._llm is not None:
            return self._llm
        path = self._settings.llm_model_path
        if not path or not Path(path).is_file():
            raise LLMError(
                "No LLM model file configured. Download a quantized .gguf model "
                "(see README 'LLM model') and set LLM_MODEL_PATH, or set "
                "LLM_BACKEND to 'extractive' for the non-neural test fallback."
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:  # pragma: no cover - depends on install
            raise LLMError(
                "llama-cpp-python is not installed. Run: pip install llama-cpp-python"
            ) from exc
        try:
            self._llm = Llama(
                model_path=str(path),
                n_ctx=self._settings.llm_n_ctx,
                n_gpu_layers=self._settings.llm_n_gpu_layers,
                n_threads=self._settings.llm_n_threads or None,
                verbose=False,
            )
        except Exception as exc:
            raise LLMError(f"Could not load LLM model '{path}': {exc}") from exc
        return self._llm

    def generate(self, messages: list[dict], evidence: list["Evidence"], max_tokens: int) -> str:
        llm = self._load()
        try:
            # create_chat_completion applies the GGUF model's own chat template,
            # which is exactly how instruct models are meant to be prompted.
            response = llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=self._settings.llm_temperature,
            )
        except Exception as exc:
            raise LLMError(f"LLM generation failed: {exc}") from exc
        try:
            text = response["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {response!r}") from exc
        text = text.strip()
        if not text:
            raise LLMError("The LLM returned an empty answer.")
        return text


class ExtractiveLLM(BaseLLM):
    """Deterministic evidence-quoting fallback — tests/CI only, NOT real AI.

    It answers with the first sentences of the best retrieved extracts plus
    their [Page N] markers. This simulates a perfectly grounded model so the
    citation/refusal/history plumbing can be tested without model weights.
    """

    backend_name = "extractive"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def is_ready(self) -> bool:
        return True

    def generate(self, messages: list[dict], evidence: list["Evidence"], max_tokens: int) -> str:
        if not evidence:
            return "This information is not in the document."
        # Quote the strongest extract in full and cite only the page it came from —
        # answers cite what they actually used, never the whole retrieval list.
        best = evidence[0].text.strip()
        return f"{best} [Page {evidence[0].page_number}]"


_BACKENDS: dict[str, type[BaseLLM]] = {
    "llama_cpp": LlamaCppLLM,
    "extractive": ExtractiveLLM,
}


class LLMService:
    """Facade used by the app: builds the configured backend once, caches it."""

    def __init__(self, settings: Settings) -> None:
        backend = settings.llm_backend
        if backend not in _BACKENDS:
            raise LLMError(
                f"Unknown LLM backend '{backend}'. Choose one of: {', '.join(_BACKENDS)}."
            )
        self._impl: BaseLLM = _BACKENDS[backend](settings)
        self.backend_name = backend

    @property
    def is_neural(self) -> bool:
        """False for the test-only extractive fallback."""
        return self.backend_name == "llama_cpp"

    def is_ready(self) -> bool:
        return self._impl.is_ready()

    def generate(self, messages: list[dict], evidence: list["Evidence"], max_tokens: int) -> str:
        return self._impl.generate(messages, evidence, max_tokens)


def extract_cited_pages(answer: str, evidence_pages: list[int]) -> list[int]:
    """Pages the answer explicitly cites with ``[Page N]`` markers.

    Only pages that were actually retrieved count — a marker for a page that
    was never in the evidence is treated as a hallucination and dropped, so
    citations can never point outside the document evidence.
    """
    valid = set(evidence_pages)
    cited = {int(n) for n in re.findall(r"\[Page\s+(\d+)\]", answer) if int(n) in valid}
    return sorted(cited)
