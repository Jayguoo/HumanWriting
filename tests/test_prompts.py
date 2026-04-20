from backend.prompts import build_draft_prompt, build_llm_humanize_prompt


def test_draft_prompt_mentions_word_count():
    sp = build_draft_prompt(word_count=1000)
    assert "1000" in sp or "1,000" in sp


def test_draft_prompt_forbids_ai_tells():
    sp = build_draft_prompt(word_count=500)
    assert "delve" in sp.lower()
    assert "em dash" in sp.lower() or "—" in sp


def test_draft_prompt_includes_persona():
    sp = build_draft_prompt(word_count=500)
    assert "student" in sp.lower()


def test_llm_humanize_prompt_preserves_content():
    sp = build_llm_humanize_prompt()
    assert "identical" in sp.lower() or "same content" in sp.lower() or "preserve" in sp.lower()
    assert "fragment" in sp.lower() or "rhythm" in sp.lower()
