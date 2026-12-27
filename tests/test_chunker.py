"""Unit tests for page-scoped chunking."""

from app.config import Settings
from app.services.chunker import Chunker
from app.services.pdf_processor import ExtractedPage


def make_settings(**overrides) -> Settings:
    base = dict(
        chunk_size=400,
        chunk_overlap=60,
        min_chunk_chars=25,
        _env_file=None,
    )
    base.update(overrides)
    return Settings(**base)


def test_every_chunk_keeps_its_page_number():
    chunker = Chunker(make_settings())
    pages = [ExtractedPage(1, "Leave policy text on page one."), ExtractedPage(2, "Revenue text on page two.")]
    chunks = chunker.chunk_pages(pages)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert "page one" in chunks[0].text
    assert "page two" in chunks[1].text


def test_chunk_ids_are_unique_and_ordered():
    chunker = Chunker(make_settings())
    pages = [ExtractedPage(1, "Alpha sentence. Beta sentence."), ExtractedPage(2, "Gamma sentence.")]
    chunks = chunker.chunk_pages(pages)

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids)


def test_no_chunk_exceeds_configured_size():
    text = ("Employees receive paid annual leave of twenty one days every year. " * 12)
    chunker = Chunker(make_settings(chunk_size=200, chunk_overlap=40))
    chunks = chunker.chunk_pages([ExtractedPage(1, text)])

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 200


def test_consecutive_chunks_share_overlap_text():
    sentences = [f"Sentence number {i} talks about topic {i} in detail." for i in range(30)]
    text = " ".join(sentences)
    chunker = Chunker(make_settings(chunk_size=220, chunk_overlap=80, min_chunk_chars=20))
    chunks = chunker.chunk_pages([ExtractedPage(1, text)])

    assert len(chunks) > 2
    # At least one trailing sentence of a chunk must reappear in the next one.
    shared = any(
        chunks[i].text.split(". ")[-1] in chunks[i + 1].text for i in range(len(chunks) - 1)
    )
    assert shared, "overlap between consecutive chunks was lost"


def test_tiny_fragments_are_dropped():
    chunker = Chunker(make_settings(min_chunk_chars=25))
    chunks = chunker.chunk_pages([ExtractedPage(1, "Page 12")])
    assert chunks == []


def test_long_sentence_without_punctuation_is_word_split():
    text = " ".join(["leavepolicy"] * 150)  # ~1650 chars, single sentence, one word repeated
    chunker = Chunker(make_settings(chunk_size=200, chunk_overlap=30, min_chunk_chars=20))
    chunks = chunker.chunk_pages([ExtractedPage(1, text)])

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 200


def test_pages_with_no_text_produce_no_chunks():
    chunker = Chunker(make_settings())
    assert chunker.chunk_pages([ExtractedPage(1, "")]) == []
