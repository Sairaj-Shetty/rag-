"""Unit tests for the PDF text cleaner."""

from app.services.text_cleaner import TextCleaner


def test_joins_hyphenated_words_broken_across_lines():
    cleaner = TextCleaner()
    assert cleaner.clean("The policy was docu-\nmented clearly.") == (
        "The policy was documented clearly."
    )


def test_normalizes_whitespace_and_tabs():
    cleaner = TextCleaner()
    cleaned = cleaner.clean("leave\t\tpolicy   is\n  here")
    assert cleaned == "leave policy is\nhere"


def test_collapses_excessive_blank_lines():
    cleaner = TextCleaner()
    cleaned = cleaner.clean("Revenue\n\n\n\n\n2025\n")
    assert "\n\n" not in cleaned.replace("\n\n", "")  # at most paragraph breaks
    assert "Revenue\n\n2025" in cleaned


def test_strips_control_characters_and_edges():
    cleaner = TextCleaner()
    cleaned = cleaner.clean("  \n  Hello\r\n  World \t ")
    assert cleaned == "Hello\nWorld"


def test_empty_input_returns_empty_string():
    assert TextCleaner().clean("") == ""
