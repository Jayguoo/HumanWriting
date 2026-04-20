import re
from backend.ai_tells import AI_TELL_SWAPS

_SWAP_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(AI_TELL_SWAPS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

def swap_ai_tells(text: str) -> str:
    def replace(match: re.Match) -> str:
        word = match.group(0)
        lower = word.lower()
        if lower not in AI_TELL_SWAPS:
            return word
        # Skip all-caps words (e.g. UTILIZE)
        if word.isupper() and len(word) > 1:
            return word
        swap = AI_TELL_SWAPS[lower]
        if word[0].isupper():
            return swap[0].upper() + swap[1:]
        return swap
    return _SWAP_PATTERN.sub(replace, text)

import random as _random

_CONTRACTION_MAP: list[tuple[str, str]] = [
    (r"\bIt is\b", "It's"),
    (r"\bit is\b", "it's"),
    (r"\bThey are\b", "They're"),
    (r"\bthey are\b", "they're"),
    (r"\bWe are\b", "We're"),
    (r"\bwe are\b", "we're"),
    (r"\bYou are\b", "You're"),
    (r"\byou are\b", "you're"),
    (r"\bI am\b", "I'm"),
    (r"\bThat is\b", "That's"),
    (r"\bthat is\b", "that's"),
    (r"\bThere is\b", "There's"),
    (r"\bthere is\b", "there's"),
    (r"\bDo not\b", "Don't"),
    (r"\bdo not\b", "don't"),
    (r"\bDoes not\b", "Doesn't"),
    (r"\bdoes not\b", "doesn't"),
    (r"\bWill not\b", "Won't"),
    (r"\bwill not\b", "won't"),
    (r"\bCannot\b", "Can't"),
    (r"\bcannot\b", "can't"),
    (r"\bIs not\b", "Isn't"),
    (r"\bis not\b", "isn't"),
    (r"\bAre not\b", "Aren't"),
    (r"\bare not\b", "aren't"),
    (r"\bHas not\b", "Hasn't"),
    (r"\bhas not\b", "hasn't"),
    (r"\bHave not\b", "Haven't"),
    (r"\bhave not\b", "haven't"),
    (r"\bHad not\b", "Hadn't"),
    (r"\bhad not\b", "hadn't"),
]

def inject_contractions(text: str, rate: float = 0.2, seed: int | None = None) -> str:
    rng = _random.Random(seed)
    result = text
    for pattern, replacement in _CONTRACTION_MAP:
        def replace(match: re.Match, _replacement: str = replacement) -> str:
            return _replacement if rng.random() < rate else match.group(0)
        result = re.sub(pattern, replace, result)
    return result

def remove_oxford_commas(text: str) -> str:
    # Match ", and" or ", or" preceded by a comma-item list; remove the Oxford comma
    return re.sub(r",(\s+(?:and|or)\s+)", r"\1", text)

_INFORMAL_STARTERS = ["And", "But", "So"]

def add_informal_starters(text: str, count: int = 2, seed: int | None = None) -> str:
    rng = _random.Random(seed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= count + 2:
        return text
    candidates = list(range(1, len(sentences) - 1))
    rng.shuffle(candidates)
    picks = set(candidates[:count])
    for i in picks:
        starter = rng.choice(_INFORMAL_STARTERS)
        s = sentences[i]
        if s and s[0].isupper():
            s = starter + " " + s[0].lower() + s[1:]
            sentences[i] = s
    return " ".join(sentences)

from statistics import stdev as _stdev

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_COORDINATOR_RE = re.compile(r"\s+(and|but|because|which|while)\s+", re.IGNORECASE)
_VARIANCE_THRESHOLD = 4.0

def _sentence_token_counts(text: str) -> list[int]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return [len(s.split()) for s in sentences]

def adjust_sentence_variance(text: str, max_iterations: int = 3) -> str:
    result = text
    for _ in range(max_iterations):
        sentences = [s for s in _SENTENCE_SPLIT_RE.split(result) if s.strip()]
        if len(sentences) < 3:
            return result
        counts = [len(s.split()) for s in sentences]
        if _stdev(counts) >= _VARIANCE_THRESHOLD:
            return result
        idx = max(range(len(sentences)), key=lambda i: counts[i])
        longest = sentences[idx]
        match = _COORDINATOR_RE.search(longest)
        if not match:
            return result
        before = longest[: match.start()].rstrip()
        after = longest[match.end():].strip()
        if not before or not after:
            return result
        before = before.rstrip(".!?,;")
        if after:
            after = after[0].upper() + after[1:]
        new_sentences = sentences[:idx] + [before + ".", after] + sentences[idx + 1:]
        result = " ".join(new_sentences)
    return result

def humanize_rule_based(text: str, seed: int | None = None) -> str:
    paragraphs = re.split(r"\n\s*\n", text)
    out = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para = swap_ai_tells(para)
        para = remove_oxford_commas(para)
        para = inject_contractions(para, rate=0.2, seed=seed)
        para = adjust_sentence_variance(para)
        para = add_informal_starters(para, count=2, seed=seed)
        out.append(para)
    return "\n\n".join(out)

from backend.prompts import build_llm_humanize_prompt

async def llm_humanize_paragraph(
    paragraph: str,
    client,
    model: str,
    seed: int | None = None,
    temperature: float = 0.85,
) -> str:
    system = build_llm_humanize_prompt()
    prompt = paragraph
    return await client.generate(
        model=model,
        prompt=prompt,
        system=system,
        temperature=temperature,
        seed=seed,
    )
