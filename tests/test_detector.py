from backend.detector import heuristic_score

def test_heuristic_score_low_for_bursty_human_text():
    text = (
        "I went. It rained, honestly the whole afternoon. "
        "Short. "
        "Then I saw the cat sitting on the porch like nothing had happened, which was weird given how much water was everywhere. "
        "Still funny though."
    )
    score = heuristic_score(text)
    assert 0.0 <= score <= 1.0
    assert score < 0.5

def test_heuristic_score_higher_for_uniform_ai_flavored_text():
    text = (
        "We will delve into this paramount topic today. "
        "It is crucial to utilize multiple frameworks here. "
        "Navigate these intricate realms with care. "
        "This multifaceted tapestry requires nuanced thought."
    )
    score = heuristic_score(text)
    assert score > 0.5

def test_heuristic_score_bounds():
    assert 0.0 <= heuristic_score("a") <= 1.0
    assert 0.0 <= heuristic_score("") <= 1.0
