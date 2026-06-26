import re
from typing import Any
from backend.prompts import MODE_MAP


def _resolve_prompt_fn(mode: str):
    return MODE_MAP.get(mode, MODE_MAP["essay"])


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _tokens_for_words(words: int) -> int:
    return int(words * 1.8) + 256


async def run_draft(
    client,
    model: str,
    assignment_prompt: str,
    word_count: int,
    mode: str = "essay",
    seed: int | None = None,
) -> str:
    target = int(word_count * 1.35)
    build_fn = _resolve_prompt_fn(mode)
    system = build_fn(target)
    extra: dict[str, Any] = {}
    # OpenRouter uses OpenAI-compatible API (max_tokens), local Ollama uses num_predict
    if type(client).__name__ == "OpenRouterClient":
        extra["max_tokens"] = _tokens_for_words(target)
    else:
        extra["num_predict"] = _tokens_for_words(target)
        extra["num_ctx"] = max(4096, _tokens_for_words(target) + 1024)
    return await client.generate(
        model=model,
        prompt=assignment_prompt,
        system=system,
        temperature=0.85,
        top_p=0.92,
        seed=seed,
        **extra,
    )

from backend.prompts import (
    build_structure_critique_prompt,
    build_micro_rewrite_prompt,
)
from backend.models import GenerationRequest
from backend.humanizer import (
    humanize_rule_based,
    llm_humanize_paragraph,
    llm_specificity_pass,
    post_llm_cleanup,
)

_AI_THRESHOLD = 0.6
_MAX_REGEN_ATTEMPTS = 3
_MIN_SCORE_DROP = 0.03
_REGEN_TEMPS = [0.85, 0.95, 1.05]


def _ensemble_score(detector, text: str) -> float:
    """Score the same text a few times and take the min.
    Many detectors have small nondeterminism or context sensitivity; taking the
    min treats a paragraph as safe if it can plausibly pass.
    """
    scores = [detector.score(text)]
    # Re-score with a one-sentence pad at the start and end to test robustness.
    padded = f"The following is student writing. {text} End of excerpt."
    try:
        scores.append(detector.score(padded))
    except Exception:
        pass
    return min(scores)


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


async def _regen_worst_sentences(
    paragraph: str,
    client,
    detector,
    model: str,
    seed: int,
) -> str:
    """Sentence-level fallback: rewrite only the highest-scoring sentences."""
    sentences = _split_sentences(paragraph)
    if len(sentences) < 3:
        return paragraph
    scored = [(i, s, detector.score(s)) for i, s in enumerate(sentences)]
    scored.sort(key=lambda t: t[2], reverse=True)
    targets = {i for i, _, sc in scored[:2] if sc >= _AI_THRESHOLD}
    if not targets:
        return paragraph
    out = list(sentences)
    for i in targets:
        rewritten = await llm_humanize_paragraph(
            paragraph=sentences[i],
            client=client,
            model=model,
            seed=seed + i,
            temperature=0.95,
            voice_index=i,
        )
        out[i] = post_llm_cleanup(rewritten)
    return " ".join(out)


async def run_humanize(
    text: str,
    aggressiveness: int,
    client,
    detector,
    model: str,
    emit,
) -> dict:
    level = aggressiveness
    processed = text

    if level >= 1:
        await emit({"type": "status", "stage": "rule_humanize"})
        processed = humanize_rule_based(processed, seed=42)

    paragraphs = split_paragraphs(processed)

    if level >= 2:
        await emit({"type": "status", "stage": "llm_humanize"})
        new_paras = []
        for i, p in enumerate(paragraphs):
            # Rotate voice across paragraphs and vary temperature/top_p for burstiness
            voice_index = i % 3
            temperature = 0.80 + (i % 3) * 0.05  # 0.80, 0.85, 0.90
            top_p = 0.90 + (i % 2) * 0.05
            rewritten = await llm_humanize_paragraph(
                paragraph=p,
                client=client,
                model=model,
                seed=i + 100,
                temperature=temperature,
                voice_index=voice_index,
                top_p=top_p,
            )
            cleaned = post_llm_cleanup(rewritten)
            # Re-inject contractions, sentence variance and informal starters
            # that the LLM rewrite tends to flatten out.
            cleaned = humanize_rule_based(cleaned, seed=200 + i)
            new_paras.append(cleaned)
        paragraphs = new_paras

    scored = [{"text": p, "score": _ensemble_score(detector, p)} for p in paragraphs]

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
                # Alternate between two rewrite strategies: voice-rotated humanize
                # on odd attempts, specificity pass on even attempts.
                if attempts % 2 == 0:
                    new_text = await llm_specificity_pass(
                        paragraph=entry["text"],
                        client=client,
                        model=model,
                        seed=3000 + idx * 10 + attempts,
                        temperature=0.7,
                    )
                else:
                    temp = _REGEN_TEMPS[min(attempts - 1, len(_REGEN_TEMPS) - 1)]
                    voice_index = (idx + attempts) % 3
                    new_text = await llm_humanize_paragraph(
                        paragraph=entry["text"],
                        client=client,
                        model=model,
                        seed=1000 + idx * 10 + attempts,
                        temperature=temp,
                        voice_index=voice_index,
                    )
                new_text = post_llm_cleanup(new_text)
                new_text = humanize_rule_based(new_text, seed=2000 + idx * 10 + attempts)
                new_score = _ensemble_score(detector, new_text)
                # Require a meaningful score drop to accept the regen
                if new_score < entry["score"] - _MIN_SCORE_DROP:
                    entry = {"text": new_text, "score": new_score}

            # Last-resort sentence-level fallback if still flagged
            if entry["score"] >= _AI_THRESHOLD:
                await emit({
                    "type": "status",
                    "stage": f"sentence-level fallback paragraph {idx + 1}",
                })
                fallback = await _regen_worst_sentences(
                    entry["text"], client, detector, model,
                    seed=5000 + idx * 10,
                )
                fallback = humanize_rule_based(fallback, seed=6000 + idx)
                fb_score = _ensemble_score(detector, fallback)
                if fb_score < entry["score"]:
                    entry = {"text": fallback, "score": fb_score}

            scored[idx] = entry

    essay = "\n\n".join(e["text"] for e in scored)
    return {"essay": essay, "paragraphs": scored}


async def run_critique_rewrite(
    draft: str,
    client,
    model: str,
    mode: str = "essay",
    seed: int | None = None,
) -> str:
    """Two-pass structural critique → micro-rewrite to break AI tells."""
    critique_prompt = build_structure_critique_prompt(mode=mode)
    rewrite_prompt = build_micro_rewrite_prompt(mode=mode)

    is_openrouter = type(client).__name__ == "OpenRouterClient"

    critique = await client.generate(
        model=model,
        prompt=draft,
        system=critique_prompt,
        temperature=0.3,
        seed=seed,
        **(dict(max_tokens=1024) if is_openrouter else dict(num_predict=1024)),
    )
    critique = critique.strip()
    if critique.startswith("Clean") or critique.startswith("No significant"):
        return draft

    rewritten = await client.generate(
        model=model,
        prompt=rewrite_prompt.replace("{{ORIGINAL}}", draft).replace("{{CRITIQUE}}", critique),
        system="",
        temperature=0.4,
        seed=seed + 1 if seed else None,
        **(
            dict(max_tokens=len(draft) + 4096)
            if is_openrouter
            else dict(num_predict=len(draft) + 4096)
        ),
    )
    return rewritten.strip()


async def run_pipeline(
    request: GenerationRequest,
    client,
    detector,
    model: str,
    emit,
) -> dict:
    await emit({"type": "status", "stage": "drafting"})
    draft = await run_draft(
        client=client,
        model=model,
        assignment_prompt=request.prompt,
        word_count=request.word_count,
        mode=request.mode,
        seed=None,
    )

    await emit({"type": "status", "stage": "critique_rewrite"})
    rewritten = await run_critique_rewrite(
        draft=draft,
        client=client,
        model=model,
        mode=request.mode,
        seed=42,
    )

    return await run_humanize(
        text=rewritten,
        aggressiveness=request.aggressiveness,
        client=client,
        detector=detector,
        model=model,
        emit=emit,
    )
