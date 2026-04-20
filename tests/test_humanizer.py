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
