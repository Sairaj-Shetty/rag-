"""Unit tests for prompt building, query expansion and citation extraction."""

from app.config import Settings
from app.services.chat import Evidence, NOT_IN_DOCUMENT, PromptBuilder, expand_query
from app.services.llm import extract_cited_pages
from app.services.session_store import ChatTurn


def make_settings(**overrides) -> Settings:
    base = dict(chat_history_turns=4, answer_context_chars=6000, _env_file=None)
    base.update(overrides)
    return Settings(**base)


def evidence(*pairs: tuple[int, str]) -> list[Evidence]:
    return [Evidence(page, text, 0.9) for page, text in pairs]


def test_system_instruction_forbids_outside_knowledge():
    messages = PromptBuilder(make_settings()).build_messages(
        "q", evidence((1, "text")), []
    )
    system = messages[0]["content"]
    assert "ONLY" in system and "[Page N]" in system and NOT_IN_DOCUMENT in system


def test_user_content_contains_numbered_extracts_with_page_markers_and_question():
    builder = PromptBuilder(make_settings())
    content = builder.build_user_content(
        "How many annual leaves are allowed?",
        evidence((1, "Employees get 21 days of paid leave."), (3, "Revenue was 10.5 million.")),
    )
    assert "Extract 1 [Page 1]:" in content and "21 days" in content
    assert "Extract 2 [Page 3]:" in content and "10.5 million" in content
    assert "Question: How many annual leaves are allowed?" in content
    assert content.rstrip().endswith("Answer (cite the pages you use with [Page N]):")


def test_context_is_capped_by_answer_context_chars():
    builder = PromptBuilder(make_settings(answer_context_chars=120))
    big = evidence((2, "x" * 300), (5, "y" * 300))
    content = builder.build_user_content("q?", big)
    assert len(content) < 600          # cap keeps the prompt small
    assert "[Page 2]" in content
    assert "[Page 5]" not in content   # second extract dropped by the cap


def test_history_is_included_as_user_assistant_pairs():
    history = [ChatTurn(1, "How many leaves?", "21 days [Page 1]", "answer", [1])]
    messages = PromptBuilder(make_settings()).build_messages(
        "what about unpaid leave?", evidence((1, "text")), history
    )
    contents = [m["content"] for m in messages]
    assert contents[1] == "How many leaves?"
    assert contents[2] == "21 days [Page 1]"
    assert "Question: what about unpaid leave?" in contents[-1]


def test_history_window_is_limited():
    history = [ChatTurn(i, f"q{i}", f"a{i}", "answer", [1]) for i in range(1, 10)]
    messages = PromptBuilder(make_settings(chat_history_turns=2)).build_messages(
        "new question", evidence((1, "text")), history
    )
    # system + last 2 turns (2 messages each) + current question
    assert len(messages) == 6
    assert messages[1]["content"] == "q8"


def test_expand_query_passes_through_self_contained_questions():
    history = [ChatTurn(1, "How many annual leaves are allowed?", "21 [Page 1]", "answer", [1])]
    question = "How many annual leaves are allowed for part-time staff members?"
    assert expand_query(question, history) == question


def test_expand_query_passes_through_short_but_complete_questions():
    """7 words, no elliptical markers: a new question must NOT be hijacked."""
    history = [ChatTurn(1, "What was the quarterly revenue?", "4.2 million [Page 1]", "answer", [1])]
    question = "What risks are mentioned in the report?"
    assert expand_query(question, history) == question


def test_expand_query_prefixes_previous_question_for_short_follow_ups():
    history = [ChatTurn(1, "How many annual leaves are allowed?", "21 [Page 1]", "answer", [1])]
    expanded = expand_query("what about part-time staff?", history)
    assert expanded == "How many annual leaves are allowed? what about part-time staff?"


def test_expand_query_treats_very_short_fragments_as_follow_ups():
    history = [ChatTurn(1, "How many annual leaves are allowed?", "21 [Page 1]", "answer", [1])]
    assert expand_query("carry forward?", history) == (
        "How many annual leaves are allowed? carry forward?"
    )


def test_expand_query_disabled_or_empty_history():
    assert expand_query("short one", [], enabled=True) == "short one"
    history = [ChatTurn(1, "How many leaves?", "21 [Page 1]", "answer", [1])]
    assert expand_query("short one", history, enabled=False) == "short one"


def test_extract_cited_pages_finds_and_sorts():
    answer = "Leave is 21 days [Page 3] and WFH is 2 days [Page 1]."
    assert extract_cited_pages(answer, [1, 3]) == [1, 3]


def test_extract_cited_pages_drops_pages_outside_the_evidence():
    answer = "Claimed [Page 99] but only page 1 was retrieved."
    assert extract_cited_pages(answer, [1]) == []


def test_extract_cited_pages_handles_no_markers():
    assert extract_cited_pages("no citations here", [1, 2]) == []
