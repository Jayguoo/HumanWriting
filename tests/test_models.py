import pytest
from pydantic import ValidationError
from backend.models import GenerationRequest, Paragraph, GenerationResult

def test_generation_request_defaults():
    req = GenerationRequest(prompt="Write an essay on X", word_count=1000)
    assert req.aggressiveness == 2

def test_generation_request_rejects_out_of_range_word_count():
    with pytest.raises(ValidationError):
        GenerationRequest(prompt="x", word_count=50)
    with pytest.raises(ValidationError):
        GenerationRequest(prompt="x", word_count=5000)

def test_paragraph_roundtrip():
    p = Paragraph(text="Hello.", score=0.3)
    assert p.text == "Hello."
    assert p.score == 0.3

def test_generation_result_structure():
    result = GenerationResult(
        run_id=1,
        essay="Full essay.",
        paragraphs=[Paragraph(text="Full essay.", score=0.3)],
    )
    assert len(result.paragraphs) == 1
