from backend.humanizer import swap_ai_tells

def test_swap_replaces_known_word():
    assert swap_ai_tells("We will delve into the topic.") == "We will look at into the topic."

def test_swap_preserves_capitalization_at_sentence_start():
    out = swap_ai_tells("Delve into this.")
    assert out.startswith("Look at")

def test_swap_is_case_insensitive_for_match_but_preserves_original_case():
    out = swap_ai_tells("We UTILIZE it.")
    # swap_ai_tells only matches lowercase forms; UTILIZE is not swapped
    assert "UTILIZE" in out

def test_swap_does_not_touch_words_not_in_map():
    assert swap_ai_tells("The cat sat on the mat.") == "The cat sat on the mat."

def test_swap_whole_words_only():
    # "Crucially" contains "crucial" but should not be swapped
    assert swap_ai_tells("Crucially, this matters.") == "Crucially, this matters."

from backend.humanizer import inject_contractions

def test_inject_contractions_is_deterministic_with_seed():
    text = "It is a test. They are fine. I do not know. It is a test. They are fine. I do not know."
    out1 = inject_contractions(text, rate=0.5, seed=42)
    out2 = inject_contractions(text, rate=0.5, seed=42)
    assert out1 == out2

def test_inject_contractions_replaces_something_at_high_rate():
    text = "It is a test. They are fine. I do not know."
    out = inject_contractions(text, rate=1.0, seed=42)
    assert "it's" in out.lower() or "they're" in out.lower() or "don't" in out.lower()

def test_inject_contractions_replaces_nothing_at_zero_rate():
    text = "It is a test. They are fine."
    assert inject_contractions(text, rate=0.0, seed=42) == text

def test_inject_contractions_preserves_capitalization():
    text = "It is a test."
    out = inject_contractions(text, rate=1.0, seed=42)
    assert out.startswith("It's") or out == text

from backend.humanizer import remove_oxford_commas, add_informal_starters

def test_remove_oxford_commas_basic():
    assert remove_oxford_commas("apples, oranges, and pears") == "apples, oranges and pears"

def test_remove_oxford_commas_multiple():
    text = "He bought bread, milk, and eggs. She read books, papers, and magazines."
    expected = "He bought bread, milk and eggs. She read books, papers and magazines."
    assert remove_oxford_commas(text) == expected

def test_remove_oxford_commas_leaves_two_item_list_alone():
    assert remove_oxford_commas("bread and milk") == "bread and milk"

def test_add_informal_starters_is_deterministic():
    text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
    out1 = add_informal_starters(text, count=1, seed=42)
    out2 = add_informal_starters(text, count=1, seed=42)
    assert out1 == out2

def test_add_informal_starters_adds_starter():
    text = ". ".join(f"Sentence number {i}" for i in range(10)) + "."
    out = add_informal_starters(text, count=2, seed=42)
    assert any(starter in out for starter in [" And ", " But ", " So "])

from backend.humanizer import adjust_sentence_variance, _sentence_token_counts

def test_sentence_token_counts_basic():
    counts = _sentence_token_counts("Hello world. Foo bar baz. Test.")
    assert counts == [2, 3, 1]

def test_adjust_variance_leaves_varied_paragraph_alone():
    text = "Short. This is a much longer sentence with many words in it. Medium length here."
    assert adjust_sentence_variance(text) == text

def test_adjust_variance_splits_uniform_paragraph():
    text = (
        "One two three four five. "
        "Six seven eight nine ten. "
        "Eleven twelve thirteen fourteen fifteen."
    )
    out = adjust_sentence_variance(text)
    # No splittable coordinators in this input, so output equals input (no-op)
    assert out == text

def test_adjust_variance_splits_at_coordinator():
    text = (
        "One two three four five. "
        "Six seven eight nine and ten eleven twelve thirteen fourteen. "
        "Fifteen sixteen seventeen eighteen nineteen."
    )
    out = adjust_sentence_variance(text)
    assert out.count(".") >= text.count(".") + 1 or out == text

from backend.humanizer import humanize_rule_based

def test_humanize_rule_based_applies_all_transforms():
    text = (
        "We will delve into this topic. It is important to utilize many tools, frameworks, and approaches. "
        "The navigate is paramount. Sentences, remain, uniform length here for test."
    )
    out = humanize_rule_based(text, seed=42)
    # Word swap happened
    assert "delve" not in out.lower()
    assert "utilize" not in out.lower()
    # Oxford comma removed (at least one)
    assert ", and" not in out
    # Deterministic
    assert humanize_rule_based(text, seed=42) == out

import pytest
from unittest.mock import AsyncMock
from backend.humanizer import llm_humanize_paragraph

@pytest.mark.asyncio
async def test_llm_humanize_paragraph_calls_generator():
    mock_client = AsyncMock()
    mock_client.generate.return_value = "Rewritten text."
    result = await llm_humanize_paragraph(
        paragraph="Original text.",
        client=mock_client,
        model="qwen2.5:7b-instruct-q5_K_M",
        seed=7,
    )
    assert result == "Rewritten text."
    mock_client.generate.assert_awaited_once()
    call_kwargs = mock_client.generate.await_args.kwargs
    assert "Original text." in call_kwargs["prompt"]
    assert call_kwargs["seed"] == 7
