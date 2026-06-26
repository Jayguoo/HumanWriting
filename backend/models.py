from pydantic import BaseModel, Field
from typing import Literal

Mode = Literal["essay", "story", "interview"]
Provider = Literal["local", "openrouter"]

class GenerationRequest(BaseModel):
    prompt: str
    mode: Mode = "essay"
    provider: Provider = "local"
    openrouter_key: str | None = None
    openrouter_model: str | None = None
    word_count: int = Field(ge=300, le=3000)
    aggressiveness: Literal[0, 1, 2, 3] = 2

class HumanizeRequest(BaseModel):
    text: str
    aggressiveness: Literal[0, 1, 2, 3] = 2

class Paragraph(BaseModel):
    text: str
    score: float  # 0.0 = very human, 1.0 = very AI

class GenerationResult(BaseModel):
    run_id: int
    essay: str
    paragraphs: list[Paragraph]
