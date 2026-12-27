"""Unit tests for the LLM backends (extractive fallback + service facade)."""

import pytest

from app.config import Settings
from app.services.chat import Evidence
from app.services.llm import ExtractiveLLM, LLMError, LLMService, LlamaCppLLM


def make_settings(**overrides) -> Settings:
    base = dict(llm_backend="extractive", llm_model_path=None, _env_file=None)
    base.update(overrides)
    return Settings(**base)


def evidence(*pairs: tuple[int, str]) -> list[Evidence]:
    return [Evidence(page, text, 0.9) for page, text in pairs]


def test_extractive_backend_quotes_best_evidence_and_cites_its_page():
    llm = ExtractiveLLM(make_settings())
    ev = evidence((1, "Employees get 21 days of paid annual leave. Unused leave may carry over."), (3, "Revenue was 10.5 million."))
    answer = llm.generate([{"role": "user", "content": "prompt"}], ev, max_tokens=100)
    assert "21 days" in answer                     # quotes the strongest extract
    assert "[Page 1]" in answer                    # cites the page it used
    assert "[Page 3]" not in answer                # not the whole retrieval list


def test_extractive_backend_is_deterministic():
    llm = ExtractiveLLM(make_settings())
    ev = evidence((2, "Employees get 21 days of paid annual leave every year."))
    a = llm.generate([], ev, 100)
    b = llm.generate([], ev, 100)
    assert a == b


def test_extractive_backend_with_no_evidence_refuses():
    llm = ExtractiveLLM(make_settings())
    assert llm.generate([], [], 100) == "This information is not in the document."


def test_service_builds_configured_backend():
    service = LLMService(make_settings(llm_backend="extractive"))
    assert service.backend_name == "extractive"
    assert service.is_ready() is True
    assert service.is_neural is False


def test_service_rejects_unknown_backend():
    with pytest.raises(LLMError):
        LLMService(make_settings(llm_backend="does_not_exist"))


def test_llama_cpp_backend_not_ready_without_model_file():
    backend = LlamaCppLLM(make_settings(llm_backend="llama_cpp", llm_model_path=None))
    assert backend.is_ready() is False


def test_llama_cpp_backend_generates_with_model_file(tmp_path):
    """Mechanical end-to-end check with a real (tiny) GGUF model when available.

    In sandboxes without model downloads this is skipped; on machines with a
    configured LLM_MODEL_PATH it verifies actual token generation.
    """
    import glob

    from app.config import Path

    candidates = sorted(glob.glob(str(tmp_path.parent / "models" / "*.gguf")))
    if not candidates:
        pytest.skip("No .gguf model file available — configure LLM_MODEL_PATH for real inference.")
    settings = make_settings(
        llm_backend="llama_cpp", llm_model_path=Path(candidates[0]), llm_n_ctx=512
    )
    backend = LlamaCppLLM(settings)
    assert backend.is_ready() is True
    answer = backend.generate(
        [{"role": "user", "content": "Say the word: document."}], evidence((1, "text")), 32
    )
    assert isinstance(answer, str) and len(answer) > 0


def test_llama_cpp_backend_raises_clear_error_when_missing(tmp_path):
    backend = LlamaCppLLM(
        make_settings(llm_backend="llama_cpp", llm_model_path=tmp_path / "missing.gguf")
    )
    with pytest.raises(LLMError) as excinfo:
        backend.generate([], [], 10)
    assert "LLM_MODEL_PATH" in str(excinfo.value)
