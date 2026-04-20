from backend.ai_tells import AI_TELL_SWAPS, FORBIDDEN_IN_DRAFT

def test_swap_map_has_core_entries():
    assert "delve" in AI_TELL_SWAPS
    assert AI_TELL_SWAPS["delve"]  # non-empty replacement
    assert "utilize" in AI_TELL_SWAPS
    assert "navigate" in AI_TELL_SWAPS
    assert "paramount" in AI_TELL_SWAPS
    assert "multifaceted" in AI_TELL_SWAPS

def test_swap_map_has_minimum_size():
    assert len(AI_TELL_SWAPS) >= 50

def test_forbidden_list_includes_phrase_starters():
    assert any("in conclusion" in f.lower() for f in FORBIDDEN_IN_DRAFT)
    assert any("it is important to note" in f.lower() for f in FORBIDDEN_IN_DRAFT)
