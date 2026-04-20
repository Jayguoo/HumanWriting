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

from backend.models import GenerationRequest
from backend.humanizer import humanize_rule_based, llm_humanize_paragraph

_AI_THRESHOLD = 0.6
_MAX_REGEN_ATTEMPTS = 3

async def run_pipeline(
    request: GenerationRequest,
    client,
    detector,
    model: str,
    emit,
) -> dict:
    level = request.aggressiveness

    await emit({"type": "status", "stage": "drafting"})
    draft = await run_draft(
        client=client,
        model=model,
        assignment_prompt=request.prompt,
        word_count=request.word_count,
        seed=None,
    )

    text = draft
    if level >= 1:
        await emit({"type": "status", "stage": "rule_humanize"})
        text = humanize_rule_based(text, seed=42)

    paragraphs = split_paragraphs(text)

    if level >= 2:
        await emit({"type": "status", "stage": "llm_humanize"})
        new_paras = []
        for i, p in enumerate(paragraphs):
            rewritten = await llm_humanize_paragraph(
                paragraph=p, client=client, model=model, seed=i + 100
            )
            new_paras.append(rewritten)
        paragraphs = new_paras

    scored = [{"text": p, "score": detector.score(p)} for p in paragraphs]

    if level >= 3:
        await emit({"type": "status", "stage": "detecting"})
        for idx, entry in enumerate(scored):
            attempts = 0
            while entry["score"] >= _AI_THRESHOLD and attempts < _MAX_REGEN_ATTEMPTS:
                attempts += 1
                await emit({
                    "type": "status",
                    "stage": f"regenerating paragraph {idx + 1} (attempt {attempts})",
                })
                new_text = await llm_humanize_paragraph(
                    paragraph=entry["text"],
                    client=client,
                    model=model,
                    seed=1000 + idx * 10 + attempts,
                    temperature=0.95,
                )
                new_score = detector.score(new_text)
                if new_score < entry["score"]:
                    entry = {"text": new_text, "score": new_score}
            scored[idx] = entry

    essay = "\n\n".join(e["text"] for e in scored)
    return {"essay": essay, "paragraphs": scored}
