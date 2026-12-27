"""Lightweight text cleaning for text extracted from PDFs.

PDF extraction produces messy text: broken words at line ends (hyphenation),
tabs, repeated spaces, page artefacts. Cleaning improves both chunk quality and
embedding quality. Intentionally simple and easy to explain in an interview.
"""

from __future__ import annotations

import re


class TextCleaner:
    """Normalise extracted PDF text without changing its meaning."""

    _HYPHENATED_WORD = re.compile(r"([A-Za-z])-\n(?=[a-z])")  # "exam-\nple" -> "example"
    _HORIZONTAL_WS = re.compile(r"[^\S\n]+")                  # tabs/odd spaces -> one space
    _MULTI_SPACE = re.compile(r" {2,}")
    _MULTI_NEWLINE = re.compile(r"\n{3,}")                    # collapse big gaps
    # PDF extraction can insert a space after a decimal point ("4. 2" -> "4.2"),
    # which would corrupt numbers in chunks, answers and citations.
    _SPLIT_DECIMAL = re.compile(r"(\d)\.\s+(\d)")

    def clean(self, raw: str) -> str:
        if not raw:
            return ""
        text = raw.replace("\r\n", "\n").replace("\r", "\n")
        # Join words that were split across lines with a hyphen.
        text = self._HYPHENATED_WORD.sub(r"\1", text)
        # Normalise horizontal whitespace, then tidy the lines themselves.
        text = self._HORIZONTAL_WS.sub(" ", text)
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)
        text = self._MULTI_SPACE.sub(" ", text)
        text = self._MULTI_NEWLINE.sub("\n\n", text)  # keep one paragraph break max
        text = self._SPLIT_DECIMAL.sub(r"\1.\2", text)
        return text.strip()
