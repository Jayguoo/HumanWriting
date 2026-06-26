import re
from backend.ai_tells import (
    AI_TELL_SWAPS,
    AI_PHRASE_SWAPS,
    AI_HEDGE_REMOVALS,
    PADDING_SWAPS,
    NOMINALIZATION_SWAPS,
    VAGUE_QUANTIFIER_SWAPS,
)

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


def strip_em_dashes(text: str) -> str:
    # Replace em/en dashes with a comma; then collapse stray double spaces/commas
    text = text.replace("—", ", ").replace("–", ", ")
    text = re.sub(r",\s*,", ",", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def fix_dropped_g(text: str) -> str:
    # "catchin'" -> "catching", "Integratin'" -> "Integrating"
    # Skip the legitimate "n't" contractions by requiring a letter before "in'"
    def repl(m: re.Match) -> str:
        return m.group(1) + "ing"
    return re.sub(r"(?<=[A-Za-z])([A-Za-z]+?)in['’]", lambda m: m.group(1) + "ing", text)


def strip_exclamations(text: str) -> str:
    # Replace "!" with "." except when inside a quoted string
    return re.sub(r"!(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)", ".", text)


_FILLER_STARTERS = [
    r"You see,?",
    r"Let me tell (?:ya|you),?",
    r"And let me tell (?:ya|you),?",
    r"Honestly,?",
    r"In summary,?",
    r"In conclusion,?",
    r"To summarize,?",
    r"Throughout (?:each|every|the) (?:phase|stage|period|era|time),?",
]


def strip_rhetorical_fillers(text: str) -> str:
    # Strip filler openers at start of paragraph or after sentence punctuation
    for sp in _FILLER_STARTERS:
        text = re.sub(rf"(?:^|(?<=[.!?]\s)){sp}\s*", "", text, flags=re.IGNORECASE)
    # Also kill "Imagine if/how ..." whole clauses after a sentence break
    text = re.sub(
        r"(?:^|(?<=[.!?]\s))Imagine (?:if|how) [^.!?]*?[.!?]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Recapitalize first letter of any sentence that got chopped
    text = re.sub(r"(?<=[.!?]\s)([a-z])", lambda m: m.group(1).upper(), text)
    # Recapitalize the very first character of the paragraph if it got lowercased
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def swap_ai_phrases(text: str) -> str:
    result = text
    for pattern, replacement in AI_PHRASE_SWAPS:
        def repl(match: re.Match, _rep: str = replacement) -> str:
            matched = match.group(0)
            expanded = match.expand(_rep) if "\\" in _rep else _rep
            if matched and matched[0].isupper() and expanded:
                return expanded[0].upper() + expanded[1:]
            return expanded
        result = re.sub(pattern, repl, result, flags=re.IGNORECASE)
    return result


# ---------- Stage 4 extensions: more cleanup methods ----------

def strip_tricolons(text: str) -> str:
    """Collapse three- or four-item parallel lists into a two-item list
    with the rest tucked into a parenthetical. Keeps grammar intact so the
    sentence's verb still attaches cleanly.

    Accepts lists that start at the beginning of a sentence or after a comma,
    and requires the list to end at a verb-ish word so we don't over-match.
    """
    item = r"[A-Za-z][A-Za-z\s\-]{1,20}?"
    lead = r"(?:(?<=^)|(?<=[.!?]\s)|(?<=,\s))"
    # Boundary after the last item: a space then a short lowercase verb-ish token
    # (regain, matter, are, is, come, came, take, took, ...) OR a comma.
    tail = r"(?=\s+(?:are|is|were|was|have|has|had|will|would|can|could|should|may|might|must|do|does|did|make|made|matter|matters|mattered|become|became|grow|grew|come|came|take|took|taken|gain|gained|lose|lost|start|started|regain|regained|play|plays|played|show|shows|showed|rise|rose|risen|fall|fell|fallen|remain|remains|represent|reflect|contribute|contributes|help|helps|support|supports|require|requires|allow|allows|enable|enables|involve|involves|include|includes|join|joined)\b|[.!?,;:])"

    four = re.compile(
        rf"{lead}({item}),\s+({item}),\s+({item})\s+and\s+({item}){tail}",
        re.IGNORECASE,
    )
    def repl4(m: re.Match) -> str:
        a, b, c, d = (m.group(i).strip() for i in range(1, 5))
        return f"{a} and {b} (along with {c} and {d})"
    text = four.sub(repl4, text, count=1)

    three = re.compile(
        rf"{lead}({item}),\s+({item})\s+and\s+({item}){tail}",
        re.IGNORECASE,
    )
    def repl3(m: re.Match) -> str:
        a, b, c = (m.group(i).strip() for i in range(1, 4))
        return f"{a} and {b} (plus {c})"
    text = three.sub(repl3, text, count=1)
    return text


def strip_padding(text: str) -> str:
    result = text
    for pattern, replacement in PADDING_SWAPS:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def strip_nominalizations(text: str) -> str:
    result = text
    for pattern, replacement in NOMINALIZATION_SWAPS:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def strip_ai_hedges(text: str) -> str:
    result = text
    for pattern in AI_HEDGE_REMOVALS:
        result = re.sub(
            rf"(?:^|(?<=[.!?]\s)){pattern}",
            "",
            result,
            flags=re.IGNORECASE,
        )
    # Recapitalize the first letter of any sentence that got chopped
    result = re.sub(r"(?<=[.!?]\s)([a-z])", lambda m: m.group(1).upper(), result)
    if result and result[0].islower():
        result = result[0].upper() + result[1:]
    return result


def strip_vague_quantifiers(text: str) -> str:
    result = text
    for pattern, replacement in VAGUE_QUANTIFIER_SWAPS:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def simplify_conjunctions(text: str) -> str:
    # Handle sentence-opening forms first with natural replacements
    text = re.sub(
        r"(?:^|(?<=[.!?]\s))As well as this,?\s*",
        "Also, ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(?:^|(?<=[.!?]\s))In addition to this,?\s*",
        "Also, ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bas well as\b", "and", text, flags=re.IGNORECASE)
    text = re.sub(r"\bin addition to\b", "besides", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcoupled with\b", "with", text, flags=re.IGNORECASE)
    return text


def post_llm_cleanup(text: str) -> str:
    text = fix_dropped_g(text)
    text = swap_ai_tells(text)
    text = swap_ai_phrases(text)
    text = strip_ai_hedges(text)
    text = strip_vague_quantifiers(text)
    text = simplify_conjunctions(text)
    text = strip_padding(text)
    text = strip_nominalizations(text)
    text = strip_tricolons(text)
    text = strip_rhetorical_fillers(text)
    text = strip_exclamations(text)
    text = strip_em_dashes(text)
    text = remove_oxford_commas(text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text

_INFORMAL_STARTERS = ["And", "But", "So"]

_STARTER_SKIP_WORDS = {
    "and", "but", "so", "or", "because", "although", "though", "while",
    "however", "therefore", "thus", "also", "plus", "yet", "still",
}

# Only lowercase the original first word if it's clearly a common non-proper-noun.
_STARTER_LOWERCASEABLE = {
    # Articles and determiners
    "the", "a", "an", "this", "that", "these", "those", "one", "another",
    "each", "every", "many", "some", "most", "few", "several", "all",
    "both", "either", "neither", "any", "no",
    # Pronouns
    "it", "they", "we", "you", "he", "she", "i", "their", "its", "his",
    "her", "our", "my", "your",
    # Subordinators / connectives
    "if", "when", "while", "after", "before", "although", "though", "once",
    "since", "as", "because", "whereas", "unless", "until",
    # Location adverbs
    "there", "here",
    # Common sentence-opening adverbs
    "recently", "historically", "typically", "generally", "often",
    "sometimes", "usually", "currently", "presently", "ultimately",
    "finally", "initially", "eventually", "unfortunately", "fortunately",
    "importantly", "interestingly", "notably", "curiously", "clearly",
    "naturally", "obviously", "surprisingly",
}


def add_informal_starters(text: str, count: int = 2, seed: int | None = None) -> str:
    rng = _random.Random(seed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= count + 2:
        return text
    candidates = list(range(1, len(sentences) - 1))
    rng.shuffle(candidates)
    picks = []
    for i in candidates:
        first_word = sentences[i].split(" ", 1)[0].strip(",.").lower() if sentences[i] else ""
        if first_word in _STARTER_SKIP_WORDS:
            continue
        picks.append(i)
        if len(picks) >= count:
            break
    for i in picks:
        starter = rng.choice(_INFORMAL_STARTERS)
        s = sentences[i]
        if not s or not s[0].isupper():
            continue
        first_word = s.split(" ", 1)[0].strip(",.;:!?").lower()
        if first_word in _STARTER_LOWERCASEABLE:
            sentences[i] = f"{starter} {s[0].lower()}{s[1:]}"
        else:
            # Probably a proper noun. Keep original casing.
            sentences[i] = f"{starter} {s}"
    return " ".join(sentences)

from statistics import stdev as _stdev

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_COORDINATOR_RE = re.compile(r",\s+(and|but|because|while)\s+", re.IGNORECASE)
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

# ---------- Stage 2 extensions: more rule-based methods ----------

_HEDGE_PHRASES = ["I think", "arguably", "in some ways", "to be fair"]


def inject_hedges(text: str, rate: float = 0.15, seed: int | None = None) -> str:
    """Occasionally prepend a hedging phrase to a mid-paragraph sentence.
    Skips sentences already starting with a conjunction or existing hedge to
    avoid stacking ("Arguably, and Recently...").
    """
    rng = _random.Random(seed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) < 3:
        return text
    existing_hedges = {h.lower().split(" ", 1)[0] for h in _HEDGE_PHRASES}
    for i in range(1, len(sentences) - 1):
        if rng.random() >= rate:
            continue
        s = sentences[i]
        if not s or not s[0].isupper():
            continue
        first_word = s.split(" ", 1)[0].strip(",.;:!?").lower()
        if first_word in _STARTER_SKIP_WORDS or first_word in existing_hedges:
            continue
        hedge = rng.choice(_HEDGE_PHRASES)
        head = hedge if hedge[0].isupper() else hedge.capitalize()
        sentences[i] = f"{head}, {s[0].lower()}{s[1:]}"
    return " ".join(sentences)


def inject_sentence_fragments(text: str, rate: float = 0.1, seed: int | None = None) -> str:
    """Randomly split a long sentence at a coordinator and turn the tail into a fragment."""
    rng = _random.Random(seed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for s in sentences:
        words = s.split()
        if len(words) < 14 or rng.random() >= rate:
            out.append(s)
            continue
        match = re.search(r",\s+(and|but|because|while|though)\s+", s, re.IGNORECASE)
        if not match:
            out.append(s)
            continue
        before = s[: match.start()].rstrip().rstrip(",;:")
        after = s[match.end():].strip().rstrip(".!?")
        if not before or not after or len(after.split()) > 8:
            out.append(s)
            continue
        out.append(before + ".")
        out.append(after.capitalize() + ".")
    return " ".join(out)


def break_tricolons(text: str, seed: int | None = None) -> str:
    """Detect `X, Y and Z` lists mid-sentence; sometimes drop Z into its own clause."""
    rng = _random.Random(seed)
    pattern = re.compile(
        r",\s+([a-z][a-z\s\-]{1,25}?),\s+([a-z][a-z\s\-]{1,25}?)\s+and\s+([a-z][a-z\s\-]{1,25}?)(?=[.,;:])",
        re.IGNORECASE,
    )
    def repl(m: re.Match) -> str:
        if rng.random() >= 0.4:
            return m.group(0)
        a, b, c = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        return f", {a} and {b} (along with {c})"
    return pattern.sub(repl, text)


_PUNCT_JITTER_PATTERN = re.compile(r"(\w+),\s+(and|but|so)\s+", re.IGNORECASE)


def jitter_punctuation(text: str, rate: float = 0.2, seed: int | None = None) -> str:
    """Occasionally swap `X, and Y` punctuation to `X; Y` or `X -- Y`."""
    rng = _random.Random(seed)
    def repl(m: re.Match) -> str:
        if rng.random() >= rate:
            return m.group(0)
        return f"{m.group(1)}; {m.group(2).lower()} "
    return _PUNCT_JITTER_PATTERN.sub(repl, text)


_PARENTHETICAL_CANDIDATES = [
    " often", " sometimes", " in practice", " at least in theory",
    " or at least it seems", " more or less",
]


def inject_parentheticals(text: str, rate: float = 0.1, seed: int | None = None) -> str:
    """Randomly wrap a short aside in parens after a verb."""
    rng = _random.Random(seed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for i, s in enumerate(sentences):
        if rng.random() >= rate:
            continue
        words = s.split()
        if len(words) < 8 or len(words) > 28:
            continue
        insert_at = rng.randint(3, min(len(words) - 2, 10))
        aside = rng.choice(_PARENTHETICAL_CANDIDATES).strip()
        words[insert_at] = f"({aside}) {words[insert_at]}"
        sentences[i] = " ".join(words)
    return " ".join(sentences)


_SOFTENERS = ["kind of", "sort of", "basically", "really", "pretty much", "more or less"]
_SOFTENER_TARGET_VERBS = {
    "is", "was", "are", "were", "seems", "seemed", "became", "becomes",
    "shows", "showed", "means", "meant", "represents",
}


def inject_softeners(text: str, rate: float = 0.08, seed: int | None = None) -> str:
    """Sprinkle softeners like 'kind of' between a subject and a copula/state verb.
    Real students do this; LLMs almost never do.
    """
    rng = _random.Random(seed)
    def repl(m: re.Match) -> str:
        if rng.random() >= rate:
            return m.group(0)
        softener = rng.choice(_SOFTENERS)
        return f"{m.group(1)} {softener} {m.group(2)}"
    pattern = re.compile(
        rf"\b(\w+)\s+({'|'.join(_SOFTENER_TARGET_VERBS)})\b",
        re.IGNORECASE,
    )
    return pattern.sub(repl, text)


_AI_OPENERS = {"the", "this", "that", "it", "these", "those", "in", "as", "with"}


def diversify_sentence_openers(text: str, seed: int | None = None) -> str:
    """If >=3 sentences in the paragraph start with the same AI opener, rewrite
    one by fronting its trailing clause or prepending a short connective.
    """
    rng = _random.Random(seed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) < 4:
        return text
    first_words = []
    for s in sentences:
        w = s.split(" ", 1)[0].strip(",.;:!?").lower() if s else ""
        first_words.append(w)
    counts: dict[str, int] = {}
    for w in first_words:
        if w in _AI_OPENERS:
            counts[w] = counts.get(w, 0) + 1
    overused = {w for w, c in counts.items() if c >= 3}
    if not overused:
        return text
    connectives = ["Still,", "Plus,", "Meanwhile,", "And so,", "On top of that,"]
    # Rewrite one sentence that uses an overused opener (skip the first sentence)
    for i in range(1, len(sentences)):
        if first_words[i] in overused:
            c = rng.choice(connectives)
            s = sentences[i]
            if s and s[0].isupper():
                sentences[i] = f"{c} {s[0].lower()}{s[1:]}"
            break
    return " ".join(sentences)


def shuffle_adjacent_sentences(text: str, rate: float = 0.1, seed: int | None = None) -> str:
    """With low probability, swap two adjacent mid-paragraph sentences.
    Preserves opening and closing sentences (which carry topical weight).
    """
    rng = _random.Random(seed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) < 5 or rng.random() >= rate:
        return text
    i = rng.randint(1, len(sentences) - 3)
    sentences[i], sentences[i + 1] = sentences[i + 1], sentences[i]
    return " ".join(sentences)


_PERSONAL_OPENERS = [
    "Honestly, one thing I noticed is that",
    "What struck me is that",
    "I've always thought that",
    "One thing worth pointing out is that",
]


def inject_personal_voice(text: str, rate: float = 0.08, seed: int | None = None) -> str:
    """Very rarely replace an impersonal opener with a personal one. Bounded to
    one injection per paragraph to avoid sounding like a diary.
    """
    rng = _random.Random(seed)
    if rng.random() >= rate:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) < 3:
        return text
    for i in range(1, len(sentences) - 1):
        s = sentences[i]
        first_word = s.split(" ", 1)[0].strip(",.;:!?").lower() if s else ""
        if first_word in {"the", "this", "that", "it"}:
            opener = rng.choice(_PERSONAL_OPENERS)
            # Strip the original article/pronoun; keep the rest
            rest = s.split(" ", 1)[1] if " " in s else ""
            if not rest:
                return text
            sentences[i] = f"{opener} {rest[0].lower()}{rest[1:]}"
            break
    return " ".join(sentences)


def humanize_rule_based(text: str, seed: int | None = None) -> str:
    paragraphs = re.split(r"\n\s*\n", text)
    out = []
    for idx, para in enumerate(paragraphs):
        para = para.strip()
        if not para:
            continue
        s = (seed or 0) + idx * 7
        para = swap_ai_tells(para)
        para = remove_oxford_commas(para)
        para = inject_contractions(para, rate=0.35, seed=s)
        para = adjust_sentence_variance(para)
        para = break_tricolons(para, seed=s + 1)
        para = inject_sentence_fragments(para, rate=0.12, seed=s + 2)
        para = inject_hedges(para, rate=0.15, seed=s + 3)
        para = jitter_punctuation(para, rate=0.2, seed=s + 4)
        para = inject_softeners(para, rate=0.08, seed=s + 5)
        para = diversify_sentence_openers(para, seed=s + 6)
        para = shuffle_adjacent_sentences(para, rate=0.1, seed=s + 7)
        para = inject_personal_voice(para, rate=0.08, seed=s + 8)
        para = add_informal_starters(para, count=2, seed=s + 9)
        out.append(para)
    return "\n\n".join(out)

from backend.prompts import build_llm_humanize_prompt, build_specificity_pass_prompt

async def llm_humanize_paragraph(
    paragraph: str,
    client,
    model: str,
    seed: int | None = None,
    temperature: float = 0.85,
    voice_index: int = 0,
    top_p: float | None = None,
) -> str:
    system = build_llm_humanize_prompt(voice_index=voice_index)
    kwargs = {
        "model": model,
        "prompt": paragraph,
        "system": system,
        "temperature": temperature,
        "seed": seed,
    }
    if top_p is not None:
        kwargs["top_p"] = top_p
    return await client.generate(**kwargs)


async def llm_specificity_pass(
    paragraph: str,
    client,
    model: str,
    seed: int | None = None,
    temperature: float = 0.7,
) -> str:
    """Second-pass rewrite that makes prose more concrete without adding facts."""
    system = build_specificity_pass_prompt()
    return await client.generate(
        model=model,
        prompt=paragraph,
        system=system,
        temperature=temperature,
        seed=seed,
    )
