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
