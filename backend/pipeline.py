import re
from backend.prompts import build_draft_prompt


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]


async def run_draft(
    client,
    model: str,
    assignment_prompt: str,
    word_count: int,
    seed: int | None = None,
) -> str:
    system = build_draft_prompt(word_count)
    return await client.generate(
        model=model,
        prompt=assignment_prompt,
        system=system,
        temperature=0.85,
        top_p=0.92,
        seed=seed,
    )
