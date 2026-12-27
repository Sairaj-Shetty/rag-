"""Evidence-grounded question answering (Phase 2).

Flow for every question:

    question -> (maybe) expand with previous question for retrieval
             -> semantic search (existing Phase 1 pipeline)
             -> evidence gate: weak/no evidence => honest refusal, no LLM call
             -> render prompt: system rules + numbered page extracts + history
             -> local LLM generates the answer (llama.cpp, quantized GGUF)
             -> extract [Page N] citations actually present in the answer
             -> store the turn in the session history (enables follow-ups)
             -> ChatAnswer

Anti-hallucination design:
- The prompt instructs the model to answer ONLY from the extracts and to reply
  with a fixed sentence when they are insufficient.
- Similarity below ``min_similarity`` never reaches the LLM at all.
- Extracted citations are intersected with retrieved page numbers, so a cited
  page always points at real evidence.
- Instructions inside uploaded PDFs are treated as document TEXT only: they
  are chunked and retrieved like any other content and can never change this
  pipeline — the system prompt is built exclusively from this file.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.services.ingest import IngestService, SessionNotFoundError
from app.services.llm import BaseLLM, extract_cited_pages
from app.services.session_store import ChatTurn, SessionStore

NOT_IN_DOCUMENT = "This information is not in the document."


class ChatError(RuntimeError):
    """Chat-specific failures that map to HTTP 409."""


@dataclass(frozen=True)
class Evidence:
    """One retrieved chunk offered to the LLM as grounding."""

    page_number: int
    text: str
    similarity: float


class PromptBuilder:
    """Renders the chat messages sent to the local LLM."""

    SYSTEM_INSTRUCTION = (
        "You are DocuMind AI, a document question-answering assistant. "
        "Answer ONLY using the numbered document extracts provided. Do not use "
        "any outside knowledge. Cite every page you use in the format [Page N]. "
        "If the extracts do not contain enough information to answer, reply with "
        "exactly: \"This information is not in the document.\" Do not invent "
        "facts, numbers or page numbers."
    )

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def build_user_content(self, question: str, evidence: list[Evidence]) -> str:
        """Numbered extracts with page markers, then the question."""
        cap = self._settings.answer_context_chars
        blocks: list[str] = []
        used = 0
        for index, item in enumerate(evidence, start=1):
            remaining = cap - used
            if remaining <= 0:
                break
            text = item.text if len(item.text) <= remaining else item.text[:remaining] + "…"
            blocks.append(f"Extract {index} [Page {item.page_number}]:\n{text}")
            used += len(text) + len(f"Extract {index} [Page {item.page_number}]:\n") + 2
        extracts = "\n\n".join(blocks)
        return (
            f"Document extracts:\n\n{extracts}\n\n"
            f"Question: {question}\n\n"
            "Answer (cite the pages you use with [Page N]):"
        )

    def build_messages(
        self,
        question: str,
        evidence: list[Evidence],
        history: list[ChatTurn],
    ) -> list[dict]:
        """system rules -> recent conversation -> context + question."""
        messages: list[dict] = [{"role": "system", "content": self.SYSTEM_INSTRUCTION}]
        recent = history[-self._settings.chat_history_turns:]
        for turn in recent:
            messages.append({"role": "user", "content": turn.question})
            messages.append({"role": "assistant", "content": turn.answer})
        messages.append({"role": "user", "content": self.build_user_content(question, evidence)})
        return messages


def expand_query(question: str, history: list[ChatTurn], enabled: bool = True) -> str:
    """Make follow-up questions retrievable — but never hijack new questions.

    A question is treated as a follow-up only when it shows an elliptical
    signal: a connector/demonstrative word ("and", "also", "that", "it", …)
    or a very short fragment ("carry forward?"). Only follow-ups are prefixed
    with the previous question. Self-contained questions ("What risks are
    mentioned in the report?") are passed through untouched — measured in the
    evaluation, where naive expansion hurt retrieval badly.
    """
    if not enabled or not history:
        return question
    lowered = question.lower().split()
    is_followup = len(lowered) <= 3 or any(
        word in lowered for word in (
            "and", "also", "about", "that", "this", "it", "those", "these",
            "them", "other", "else",
        )
    )
    if not is_followup:
        return question
    previous = history[-1].question
    if previous.lower() == question.lower():
        return question
    return f"{previous} {question}"


class ChatService:
    """Answers questions with the retrieved-evidence + local-LLM pipeline."""

    def __init__(
        self,
        settings: Settings,
        ingest: IngestService,
        llm: BaseLLM,
        sessions: SessionStore,
        prompts: PromptBuilder | None = None,
    ) -> None:
        self._settings = settings
        self._ingest = ingest
        self._llm = llm
        self._sessions = sessions
        self._prompts = prompts or PromptBuilder(settings)

    def answer(self, session_id: str, question: str, top_k: int | None) -> dict:
        record = self._sessions.get(session_id)
        if record is None:
            raise SessionNotFoundError(session_id)
        if record.status != "ready":
            raise ChatError(
                f"Document for session '{session_id}' is not ready (status: {record.status})."
            )

        history = self._sessions.get_history(session_id)
        retrieval_query = expand_query(
            question, history, enabled=self._settings.retrieve_with_history
        )
        retrieved = self._ingest.search(session_id, retrieval_query, top_k)
        evidence = [
            Evidence(page_number=c["page_number"], text=c["text"], similarity=c["similarity"])
            for c in retrieved
        ]
        max_similarity = max((e.similarity for e in evidence), default=0.0)

        # --- evidence gate: refuse before calling the LLM ----------------------
        if not evidence or max_similarity < self._settings.min_similarity:
            answer_text = NOT_IN_DOCUMENT
            cited_pages: list[int] = []
            status = "no_evidence"
        else:
            messages = self._prompts.build_messages(question, evidence, history)
            answer_text = self._llm.generate(
                messages, evidence, max_tokens=self._settings.llm_max_new_tokens
            )
            cited_pages = extract_cited_pages(
                answer_text, [e.page_number for e in evidence]
            )
            status = "answer"

        turn = ChatTurn(
            turn_index=len(history) + 1,
            question=question,
            answer=answer_text,
            status=status,
            pages=cited_pages,
        )
        self._sessions.append_turn(session_id, turn)

        return {
            "session_id": session_id,
            "answer": answer_text,
            "status": status,
            "cited_pages": cited_pages,
            "sources": [
                {
                    "page_number": e.page_number,
                    "chunk_id": retrieved[i]["chunk_id"],
                    "similarity": round(e.similarity, 4),
                    "text": e.text[:500],
                }
                for i, e in enumerate(evidence)
            ],
            "max_similarity": round(max_similarity, 4),
            "min_similarity_threshold": self._settings.min_similarity,
            "turn_index": turn.turn_index,
        }
