from pydantic import BaseModel, Field
from typing import Literal

class GenerationRequest(BaseModel):
    prompt: str
    word_count: int = Field(ge=300, le=3000)
    aggressiveness: Literal[0, 1, 2, 3] = 2

class Paragraph(BaseModel):
    text: str
    score: float  # 0.0 = very human, 1.0 = very AI

class GenerationResult(BaseModel):
    run_id: int
    essay: str
    paragraphs: list[Paragraph]
