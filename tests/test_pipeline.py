import pytest
from unittest.mock import AsyncMock
from backend.pipeline import split_paragraphs, run_draft


def test_split_paragraphs_by_blank_lines():
    text = "First para.\n\nSecond para.\n\nThird para."
    assert split_paragraphs(text) == ["First para.", "Second para.", "Third para."]


def test_split_paragraphs_ignores_leading_trailing_whitespace():
    text = "\n\n  First.\n\nSecond.\n\n"
    assert split_paragraphs(text) == ["First.", "Second."]


def test_split_paragraphs_single_para():
    assert split_paragraphs("Just one.") == ["Just one."]


@pytest.mark.asyncio
async def test_run_draft_calls_generator_with_draft_prompt():
    client = AsyncMock()
    client.generate.return_value = "Drafted essay text."
    result = await run_draft(
        client=client,
        model="qwen2.5:7b-instruct-q5_K_M",
        assignment_prompt="write about X",
        word_count=500,
        seed=1,
    )
    assert result == "Drafted essay text."
    kwargs = client.generate.await_args.kwargs
    assert "write about X" in kwargs["prompt"]
    # Pipeline overshoots the requested word count; system prompt includes the
    # overshot target, and num_predict is set to a generous token budget.
    assert kwargs.get("num_predict", 0) > 500
    assert any(str(n) in kwargs["system"] for n in [500, 600, 675, 700])

from backend.pipeline import run_pipeline
from backend.models import GenerationRequest

class FakeDetector:
    name = "fake"
    def __init__(self, scores):
        self._scores = scores
        self._idx = 0
    def score(self, text):
        s = self._scores[self._idx % len(self._scores)]
        self._idx += 1
        return s

@pytest.mark.asyncio
async def test_pipeline_level_0_returns_draft_only():
    client = AsyncMock()
    client.generate.side_effect = [
        "Draft paragraph one.\n\nDraft paragraph two.",
        "Clean — no significant structural issues.",
    ]
    detector = FakeDetector([0.1, 0.1])
    events = []

    async def emit(evt):
        events.append(evt)

    req = GenerationRequest(prompt="p", word_count=500, aggressiveness=0)
    result = await run_pipeline(
        request=req, client=client, detector=detector, model="m", emit=emit
    )
    assert "Draft paragraph one" in result["essay"]
    assert client.generate.await_count == 2

@pytest.mark.asyncio
async def test_pipeline_level_3_triggers_regeneration_for_ai_flagged_paragraph():
    client = AsyncMock()
    client.generate.side_effect = [
        "Para one.\n\nPara two.",
        "- Rule of three: three beats delivered in sequence\n- Reflective ending: last paragraph summarizes lesson",
        "Para one.\n\nPara two reworked ending.",
        "Humanized para one.",
        "Humanized para two.",
        "Regen para two v1.",
    ]
    # Scores (ensemble = 2 detector calls per paragraph):
    # para1 initial (0.1, 0.2) -> 0.1 (pass);
    # para2 initial (0.9, 0.9) -> 0.9 (flag);
    # para2 regen (0.2, 0.2) -> 0.2 (accept)
    detector = FakeDetector([0.1, 0.2, 0.9, 0.9, 0.2, 0.2])
    events = []
    async def emit(evt): events.append(evt)

    req = GenerationRequest(prompt="p", word_count=500, aggressiveness=3)
    result = await run_pipeline(
        request=req, client=client, detector=detector, model="m", emit=emit
    )
    assert len(result["paragraphs"]) == 2
    assert "Regen" in result["paragraphs"][1]["text"]

@pytest.mark.asyncio
async def test_pipeline_emits_status_events():
    client = AsyncMock()
    client.generate.side_effect = [
        "Only one paragraph.",
        "Clean — no significant structural issues.",
        "Humanized paragraph.",
    ]
    detector = FakeDetector([0.1])
    events = []
    async def emit(evt): events.append(evt)

    req = GenerationRequest(prompt="p", word_count=500, aggressiveness=2)
    await run_pipeline(request=req, client=client, detector=detector, model="m", emit=emit)
    statuses = [e["stage"] for e in events if e["type"] == "status"]
    assert "drafting" in statuses
    assert "critique_rewrite" in statuses
    assert "rule_humanize" in statuses
    assert "llm_humanize" in statuses
