"""Page-scoped text chunking with configurable size and overlap.

Why chunks stay inside a single PDF page: every chunk then has exactly one
page number, so citations are always exact and simple to explain. The cost is
slightly more chunks than cross-page merging would produce — acceptable for a
lightweight, correct-by-construction design.

How chunks are built:
1. Split page text into sentence-ish pieces (long sentences are split by words).
2. Greedily pack pieces into windows of at most ``chunk_size`` characters.
3. When a page overflows, start the next window with the trailing sentences of
   the previous one (``chunk_overlap`` characters) so no fact is split at a
   boundary and lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import Settings
from app.services.pdf_processor import ExtractedPage


@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of text that belongs to exactly one PDF page."""

    chunk_id: str
    text: str
    page_number: int


class Chunker:
    """Turn extracted pages into overlapping, page-scoped chunks."""

    # Sentence-ish pieces: text up to and including a . ! ? terminator, plus the tail.
    _SENTENCE = re.compile(r"[^.!?]*[.!?]+|[^.!?]+$")

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def chunk_pages(self, pages: list[ExtractedPage]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            for piece in self._split_page(page.text):
                chunks.append(
                    Chunk(
                        chunk_id=f"c{len(chunks):04d}_p{page.page_number}",
                        text=piece,
                        page_number=page.page_number,
                    )
                )
        return chunks

    # ------------------------------------------------------------------ internals
    def _split_page(self, text: str) -> list[str]:
        s = self._settings
        size = max(s.chunk_size, 100)
        overlap = min(s.chunk_overlap, size // 2)
        min_chars = s.min_chunk_chars

        if len(text) <= size:
            return [text] if len(text) >= min_chars else []

        windows: list[list[str]] = []
        current: list[str] = []
        current_len = 0
        for piece in self._to_pieces(text, size):
            if current and current_len + len(piece) + 1 > size:
                windows.append(current)
                tail = self._overlap_tail(windows[-1], overlap)
                tail_len = sum(len(p) + 1 for p in tail) - 1
                # Keep the overlap only if it still fits within chunk_size.
                if tail_len + len(piece) + 1 > size:
                    tail, tail_len = [], 0
                current = list(tail)
                current_len = tail_len
            current.append(piece)
            current_len += len(piece) + 1
        if current:
            windows.append(current)

        result = [" ".join(parts).strip() for parts in windows]
        # Drop tiny trailing fragments; keep everything of real substance.
        return [w for w in result if len(w) >= min_chars]

    @staticmethod
    def _to_pieces(text: str, size: int) -> list[str]:
        """Sentence-ish pieces, each guaranteed to fit within ``size`` chars."""
        pieces: list[str] = []
        for match in Chunker._SENTENCE.findall(text):
            sentence = match.strip()
            if not sentence:
                continue
            if len(sentence) <= size:
                pieces.append(sentence)
                continue
            # Very long sentence (no punctuation): split by words, hard-slice giants.
            buffer = ""
            for word in sentence.split():
                while len(word) > size:  # pathological single "word" (e.g. a URL)
                    pieces.append(word[:size])
                    word = word[size:]
                candidate = f"{buffer} {word}" if buffer else word
                if len(candidate) > size and buffer:
                    pieces.append(buffer)
                    buffer = word
                else:
                    buffer = candidate
            if buffer:
                pieces.append(buffer)
        return pieces

    @staticmethod
    def _overlap_tail(window: list[str], overlap: int) -> list[str]:
        """Trailing sentences of a window, up to ``overlap`` characters total."""
        tail: list[str] = []
        total = 0
        for piece in reversed(window):
            if total + len(piece) + 1 > overlap:
                break
            tail.insert(0, piece)
            total += len(piece) + 1
        return tail
