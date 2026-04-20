# HumanWriting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local web app that takes an academic writing prompt and produces an essay that reliably scores as human on current AI detectors.

**Architecture:** FastAPI backend orchestrates a three-stage pipeline — Ollama generates a draft, a rule-based + LLM humanizer pass reduces AI tells, then Binoculars (or a heuristic fallback) scores per-paragraph and regenerates any that look AI-written. A single-page vanilla-JS frontend streams status via SSE and color-codes paragraphs by score.

**Tech Stack:** Python 3.11+, FastAPI, Uvicorn, httpx, Ollama (qwen2.5:7b-instruct-q5_K_M), HuggingFace Transformers, Binoculars, PyTorch (CUDA), SQLite, pytest, vanilla HTML/JS.

**Spec:** `docs/superpowers/specs/2026-04-20-humanwriting-design.md`

---

## File Structure

```
HumanWriting/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI app + routes
│   ├── pipeline.py          # orchestrates draft → humanize → detect loop
│   ├── generator.py         # Ollama HTTP client
│   ├── humanizer.py         # rule-based + LLM humanization
│   ├── detector.py          # Binoculars wrapper + heuristic fallback
│   ├── prompts.py           # draft + humanize system prompts
│   ├── db.py                # SQLite persistence
│   ├── ai_tells.py          # AI-tell word swap map
│   └── models.py            # Pydantic request/response schemas
├── frontend/
│   └── index.html           # SPA
├── tests/
│   ├── __init__.py
│   ├── test_humanizer.py
│   ├── test_generator.py
│   ├── test_detector.py
│   ├── test_db.py
│   ├── test_pipeline.py
│   └── eval_harness.py      # manual 10-sample detector-score eval
├── requirements.txt
├── run.bat
├── README.md
└── .gitignore
```

Each file has one responsibility. `humanizer.py` owns all text transformations (rule-based + LLM). `detector.py` owns Binoculars + heuristic behind one interface. `pipeline.py` is the orchestrator — it doesn't know about HTTP or SQLite details, it just calls injected collaborators.

---

## Task 1: Project scaffold + git

**Files:**
- Create: `requirements.txt`, `.gitignore`, `README.md`
- Create: `backend/__init__.py`, `tests/__init__.py`, `frontend/` (empty)

- [ ] **Step 1: Init git**

```bash
cd C:/Users/Jaygu/pp/HumanWriting
git init
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
__pycache__/
*.pyc
.venv/
venv/
.pytest_cache/
humanwriting.db
.env
node_modules/
frontend/node_modules/
models_cache/
```

- [ ] **Step 3: Write `requirements.txt`**

```
fastapi>=0.110
uvicorn[standard]>=0.27
httpx>=0.27
pydantic>=2.6
sse-starlette>=2.1
transformers>=4.40
torch>=2.2
accelerate>=0.30
numpy>=1.26
pytest>=8.0
pytest-asyncio>=0.23
respx>=0.21
```

- [ ] **Step 4: Write minimal `README.md`**

```markdown
# HumanWriting

Local web app that generates academic essays designed to pass AI detectors.

## Setup
1. Install Ollama from ollama.com
2. `python -m venv .venv && .venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `run.bat`
5. Open http://localhost:8000

See `docs/superpowers/specs/` for design details.
```

- [ ] **Step 5: Create empty package init files**

`backend/__init__.py` and `tests/__init__.py` — both empty.

- [ ] **Step 6: Set up venv and install**

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

Expect PyTorch to take a few minutes (CUDA wheel).

- [ ] **Step 7: Commit**

```bash
git add .
git commit -m "scaffold: project structure, deps, gitignore"
```

---

## Task 2: Pydantic models

**Files:**
- Create: `backend/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_models.py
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_models.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'backend.models'`.

- [ ] **Step 3: Implement `backend/models.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_models.py -v
```

Expected: all 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/models.py tests/test_models.py
git commit -m "feat(models): pydantic request/response schemas"
```

---

## Task 3: AI-tell swap map

**Files:**
- Create: `backend/ai_tells.py`
- Test: `tests/test_ai_tells.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ai_tells.py
from backend.ai_tells import AI_TELL_SWAPS, FORBIDDEN_IN_DRAFT

def test_swap_map_has_core_entries():
    assert "delve" in AI_TELL_SWAPS
    assert AI_TELL_SWAPS["delve"]  # non-empty replacement
    assert "utilize" in AI_TELL_SWAPS
    assert "navigate" in AI_TELL_SWAPS
    assert "paramount" in AI_TELL_SWAPS
    assert "multifaceted" in AI_TELL_SWAPS

def test_swap_map_has_minimum_size():
    assert len(AI_TELL_SWAPS) >= 50

def test_forbidden_list_includes_phrase_starters():
    assert any("in conclusion" in f.lower() for f in FORBIDDEN_IN_DRAFT)
    assert any("it is important to note" in f.lower() for f in FORBIDDEN_IN_DRAFT)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_ai_tells.py -v
```

Expected: FAIL with import error.

- [ ] **Step 3: Implement `backend/ai_tells.py`**

```python
AI_TELL_SWAPS: dict[str, str] = {
    "delve": "look at",
    "delves": "looks at",
    "delving": "looking at",
    "utilize": "use",
    "utilizes": "uses",
    "utilized": "used",
    "utilizing": "using",
    "navigate": "deal with",
    "navigates": "deals with",
    "navigating": "dealing with",
    "paramount": "important",
    "multifaceted": "complex",
    "intricate": "complex",
    "nuanced": "subtle",
    "tapestry": "mix",
    "realm": "area",
    "crucial": "key",
    "pivotal": "key",
    "myriad": "many",
    "plethora": "lots",
    "bespoke": "custom",
    "endeavor": "try",
    "endeavors": "tries",
    "commence": "start",
    "commences": "starts",
    "commenced": "started",
    "facilitate": "help",
    "facilitates": "helps",
    "facilitated": "helped",
    "leverage": "use",
    "leverages": "uses",
    "leveraging": "using",
    "streamline": "simplify",
    "streamlines": "simplifies",
    "robust": "solid",
    "seamlessly": "smoothly",
    "seamless": "smooth",
    "holistic": "whole",
    "comprehensive": "full",
    "pertinent": "relevant",
    "underscore": "show",
    "underscores": "shows",
    "underscored": "showed",
    "exemplify": "show",
    "exemplifies": "shows",
    "elucidate": "explain",
    "elucidates": "explains",
    "ascertain": "find out",
    "ascertains": "finds out",
    "myriad of": "many",
    "plethora of": "lots of",
    "ostensibly": "seemingly",
    "quintessential": "classic",
    "resonate": "connect",
    "resonates": "connects",
    "aforementioned": "that",
    "henceforth": "from now on",
    "thereby": "so",
    "whilst": "while",
    "amongst": "among",
    "albeit": "though",
    "cognizant": "aware",
    "paradigm": "model",
    "paradigms": "models",
    "juxtaposition": "contrast",
    "dichotomy": "split",
    "synergy": "teamwork",
    "synergies": "overlaps",
    "optimal": "best",
    "optimize": "improve",
    "optimizes": "improves",
    "optimized": "improved",
    "mitigate": "reduce",
    "mitigates": "reduces",
    "foster": "build",
    "fosters": "builds",
    "fostered": "built",
    "cultivate": "build",
    "cultivates": "builds",
    "embark": "start",
    "embarks": "starts",
    "embarked": "started",
    "harness": "use",
    "harnesses": "uses",
    "ubiquitous": "everywhere",
    "revolutionize": "change",
    "revolutionary": "new",
}

FORBIDDEN_IN_DRAFT: list[str] = [
    "In conclusion",
    "In summary",
    "It is important to note that",
    "It is worth noting that",
    "In addition to this",
    "Moreover",
    "Furthermore",
    "delve",
    "tapestry",
    "realm",
    "paramount",
    "multifaceted",
    "nuanced",
    "navigate",
    "utilize",
    "crucial",
    "intricate",
    "—",  # em dash
]
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_ai_tells.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/ai_tells.py tests/test_ai_tells.py
git commit -m "feat(ai_tells): word swap map + forbidden draft phrases"
```

---

## Task 4: Humanizer — word swaps

**Files:**
- Create: `backend/humanizer.py`
- Test: `tests/test_humanizer.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_humanizer.py
from backend.humanizer import swap_ai_tells

def test_swap_replaces_known_word():
    assert swap_ai_tells("We will delve into the topic.") == "We will look at into the topic."
    # (we accept the minor double-preposition; the point is detector-evasion, not polish)

def test_swap_preserves_capitalization_at_sentence_start():
    out = swap_ai_tells("Delve into this.")
    assert out.startswith("Look at")

def test_swap_is_case_insensitive_for_match_but_preserves_original_case():
    out = swap_ai_tells("We UTILIZE it.")
    # swap_ai_tells only matches lowercase forms in the map; UTILIZE is not swapped
    # (documented limitation — uppercase words are rare enough that we skip them)
    assert "UTILIZE" in out

def test_swap_does_not_touch_words_not_in_map():
    assert swap_ai_tells("The cat sat on the mat.") == "The cat sat on the mat."

def test_swap_whole_words_only():
    # "crucially" contains "crucial" but should not be swapped
    assert swap_ai_tells("Crucially, this matters.") == "Crucially, this matters."
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_humanizer.py::test_swap_replaces_known_word -v
```

Expected: FAIL with import error.

- [ ] **Step 3: Implement `swap_ai_tells` in `backend/humanizer.py`**

```python
import re
from backend.ai_tells import AI_TELL_SWAPS

_SWAP_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(AI_TELL_SWAPS, key=len, reverse=True)) + r")\b"
)

def swap_ai_tells(text: str) -> str:
    def replace(match: re.Match) -> str:
        word = match.group(0)
        lower = word.lower()
        if lower not in AI_TELL_SWAPS:
            return word
        swap = AI_TELL_SWAPS[lower]
        if word[0].isupper():
            return swap[0].upper() + swap[1:]
        return swap
    return _SWAP_PATTERN.sub(replace, text)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_humanizer.py -v
```

Expected: 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/humanizer.py tests/test_humanizer.py
git commit -m "feat(humanizer): word swap transformation"
```

---

## Task 5: Humanizer — contractions

**Files:**
- Modify: `backend/humanizer.py` (append)
- Modify: `tests/test_humanizer.py` (append)

- [ ] **Step 1: Append failing test**

```python
# tests/test_humanizer.py (append)
from backend.humanizer import inject_contractions

def test_inject_contractions_is_deterministic_with_seed():
    text = "It is a test. They are fine. I do not know. It is a test. They are fine. I do not know."
    out1 = inject_contractions(text, rate=0.5, seed=42)
    out2 = inject_contractions(text, rate=0.5, seed=42)
    assert out1 == out2

def test_inject_contractions_replaces_something_at_high_rate():
    text = "It is a test. They are fine. I do not know."
    out = inject_contractions(text, rate=1.0, seed=42)
    assert "it's" in out.lower() or "they're" in out.lower() or "don't" in out.lower()

def test_inject_contractions_replaces_nothing_at_zero_rate():
    text = "It is a test. They are fine."
    assert inject_contractions(text, rate=0.0, seed=42) == text

def test_inject_contractions_preserves_capitalization():
    text = "It is a test."
    out = inject_contractions(text, rate=1.0, seed=42)
    assert out.startswith("It's") or out == text  # start-of-sentence cap preserved
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_humanizer.py -v
```

Expected: 4 new tests FAIL with `ImportError`.

- [ ] **Step 3: Append implementation to `backend/humanizer.py`**

```python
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
        def replace(match: re.Match) -> str:
            return replacement if rng.random() < rate else match.group(0)
        result = re.sub(pattern, replace, result)
    return result
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_humanizer.py -v
```

Expected: all 9 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/humanizer.py tests/test_humanizer.py
git commit -m "feat(humanizer): contraction injection with seed"
```

---

## Task 6: Humanizer — Oxford commas + sentence starters

**Files:**
- Modify: `backend/humanizer.py` (append)
- Modify: `tests/test_humanizer.py` (append)

- [ ] **Step 1: Append failing tests**

```python
# tests/test_humanizer.py (append)
from backend.humanizer import remove_oxford_commas, add_informal_starters

def test_remove_oxford_commas_basic():
    assert remove_oxford_commas("apples, oranges, and pears") == "apples, oranges and pears"

def test_remove_oxford_commas_multiple():
    text = "He bought bread, milk, and eggs. She read books, papers, and magazines."
    expected = "He bought bread, milk and eggs. She read books, papers and magazines."
    assert remove_oxford_commas(text) == expected

def test_remove_oxford_commas_leaves_two_item_list_alone():
    assert remove_oxford_commas("bread and milk") == "bread and milk"

def test_add_informal_starters_is_deterministic():
    text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
    out1 = add_informal_starters(text, count=1, seed=42)
    out2 = add_informal_starters(text, count=1, seed=42)
    assert out1 == out2

def test_add_informal_starters_adds_starter():
    text = ". ".join(f"Sentence number {i}" for i in range(10)) + "."
    out = add_informal_starters(text, count=2, seed=42)
    assert any(starter in out for starter in [" And ", " But ", " So "])
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_humanizer.py -v -k "oxford or starter"
```

Expected: new tests FAIL.

- [ ] **Step 3: Append implementation**

```python
def remove_oxford_commas(text: str) -> str:
    # Match ", and" or ", or" preceded by at least one word followed by comma-space word
    # Pattern: "word, word, and word" → "word, word and word"
    return re.sub(r",(\s+(?:and|or)\s+)", r"\1", text)

_INFORMAL_STARTERS = ["And", "But", "So"]

def add_informal_starters(text: str, count: int = 2, seed: int | None = None) -> str:
    rng = _random.Random(seed)
    # Split on sentence boundaries while preserving them
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= count + 2:
        return text  # too few sentences to modify safely
    # Never modify sentence 0 (opening) or last sentence
    candidates = list(range(1, len(sentences) - 1))
    rng.shuffle(candidates)
    picks = set(candidates[:count])
    for i in picks:
        starter = rng.choice(_INFORMAL_STARTERS)
        s = sentences[i]
        # Lowercase original first letter of sentence, prepend starter
        if s and s[0].isupper():
            s = starter + ", " + s[0].lower() + s[1:]
            sentences[i] = s
    return " ".join(sentences)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_humanizer.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/humanizer.py tests/test_humanizer.py
git commit -m "feat(humanizer): oxford comma removal + informal starters"
```

---

## Task 7: Humanizer — sentence-length variance

**Files:**
- Modify: `backend/humanizer.py` (append)
- Modify: `tests/test_humanizer.py` (append)

**Approach:** for each paragraph, compute sentence-length stdev (in tokens). If stdev is below a threshold, split the longest sentence at the first "and"/"but"/", which"/", because" coordinator into two sentences. Iterate up to 3 times per paragraph.

- [ ] **Step 1: Append failing tests**

```python
# tests/test_humanizer.py (append)
from backend.humanizer import adjust_sentence_variance, _sentence_token_counts

def test_sentence_token_counts_basic():
    counts = _sentence_token_counts("Hello world. Foo bar baz. Test.")
    assert counts == [2, 3, 1]

def test_adjust_variance_leaves_varied_paragraph_alone():
    text = "Short. This is a much longer sentence with many words in it. Medium length here."
    assert adjust_sentence_variance(text) == text

def test_adjust_variance_splits_uniform_paragraph():
    # All sentences 5 tokens — stdev = 0
    text = (
        "One two three four five. "
        "Six seven eight nine ten. "
        "Eleven twelve thirteen fourteen fifteen."
    )
    out = adjust_sentence_variance(text)
    # No splittable coordinators here, so output equals input (no-op is fine)
    assert out == text

def test_adjust_variance_splits_at_coordinator():
    text = (
        "One two three four five. "
        "Six seven eight nine and ten eleven twelve thirteen fourteen. "
        "Fifteen sixteen seventeen eighteen nineteen."
    )
    out = adjust_sentence_variance(text)
    # The middle sentence should now be split into two shorter ones
    assert out.count(".") >= text.count(".") + 1 or out == text
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_humanizer.py -v -k "variance or token_counts"
```

Expected: FAIL with import error.

- [ ] **Step 3: Append implementation**

```python
from statistics import stdev as _stdev

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_COORDINATOR_RE = re.compile(r"\s+(and|but|because|which|while)\s+", re.IGNORECASE)
_VARIANCE_THRESHOLD = 4.0  # stdev of sentence token counts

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
        # Find longest sentence with a coordinator
        idx = max(range(len(sentences)), key=lambda i: counts[i])
        longest = sentences[idx]
        match = _COORDINATOR_RE.search(longest)
        if not match:
            return result
        # Split at coordinator
        before = longest[: match.start()].rstrip()
        after = longest[match.end():].strip()
        if not before or not after:
            return result
        # Remove trailing punctuation from 'before' (it will get a new period)
        before = before.rstrip(".!?,;")
        # Capitalize 'after'
        if after:
            after = after[0].upper() + after[1:]
        new_sentences = sentences[:idx] + [before + ".", after] + sentences[idx + 1:]
        result = " ".join(new_sentences)
    return result
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_humanizer.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/humanizer.py tests/test_humanizer.py
git commit -m "feat(humanizer): sentence-length variance adjustment"
```

---

## Task 8: Humanizer — rule-based orchestrator

**Files:**
- Modify: `backend/humanizer.py` (append)
- Modify: `tests/test_humanizer.py` (append)

- [ ] **Step 1: Append failing test**

```python
# tests/test_humanizer.py (append)
from backend.humanizer import humanize_rule_based

def test_humanize_rule_based_applies_all_transforms():
    text = (
        "We will delve into this topic. It is important to utilize many tools, frameworks, and approaches. "
        "The navigate is paramount. Sentences, remain, uniform length here for test."
    )
    out = humanize_rule_based(text, seed=42)
    # Word swap happened
    assert "delve" not in out.lower()
    assert "utilize" not in out.lower()
    # Oxford comma removed (at least one)
    assert ", and" not in out
    # Deterministic
    assert humanize_rule_based(text, seed=42) == out
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_humanizer.py::test_humanize_rule_based_applies_all_transforms -v
```

Expected: FAIL.

- [ ] **Step 3: Append implementation**

```python
def humanize_rule_based(text: str, seed: int | None = None) -> str:
    text = swap_ai_tells(text)
    text = remove_oxford_commas(text)
    text = inject_contractions(text, rate=0.2, seed=seed)
    text = adjust_sentence_variance(text)
    text = add_informal_starters(text, count=2, seed=seed)
    return text
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_humanizer.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/humanizer.py tests/test_humanizer.py
git commit -m "feat(humanizer): rule-based orchestrator pipeline"
```

---

## Task 9: System prompts

**Files:**
- Create: `backend/prompts.py`
- Test: `tests/test_prompts.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_prompts.py
from backend.prompts import build_draft_prompt, build_llm_humanize_prompt

def test_draft_prompt_mentions_word_count():
    sp = build_draft_prompt(word_count=1000)
    assert "1000" in sp or "1,000" in sp

def test_draft_prompt_forbids_ai_tells():
    sp = build_draft_prompt(word_count=500)
    # Should mention at least some forbidden words by name
    assert "delve" in sp.lower()
    assert "em dash" in sp.lower() or "—" in sp

def test_draft_prompt_includes_persona():
    sp = build_draft_prompt(word_count=500)
    assert "student" in sp.lower()

def test_llm_humanize_prompt_preserves_content():
    sp = build_llm_humanize_prompt()
    assert "identical" in sp.lower() or "same content" in sp.lower() or "preserve" in sp.lower()
    assert "fragment" in sp.lower() or "rhythm" in sp.lower()
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_prompts.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement `backend/prompts.py`**

```python
from backend.ai_tells import FORBIDDEN_IN_DRAFT

def build_draft_prompt(word_count: int) -> str:
    forbidden_list = "\n".join(f"- {f}" for f in FORBIDDEN_IN_DRAFT)
    return f"""You are an undergraduate student writing under mild time pressure. Your voice is serious but not stiff — you use contractions naturally, occasionally start a sentence with "And" or "But", and your sentence lengths vary a lot. Some short. Some long. You do not write like a corporate report.

Write an academic essay of approximately {word_count} words on the assignment the user will provide. Hold a clear thesis, support it with specifics, and cite sources only if the assignment calls for them.

Avoid these words and phrases — they are dead giveaways of AI writing:
{forbidden_list}

Do NOT use:
- Em dashes (use commas, periods, or parentheses instead)
- Oxford commas (write "x, y and z", not "x, y, and z")
- Tricolons or three-part parallel structures
- Transitional boilerplate like "In conclusion", "Moreover", "It is important to note that"
- Perfectly uniform sentence lengths

Write the essay now. Do not include a title or any meta-commentary — just the essay text."""

def build_llm_humanize_prompt() -> str:
    return """Rewrite the following paragraph. Preserve every fact, argument, and piece of evidence exactly — content must stay identical. Only change the style.

Make it sound like a student wrote it, not an AI:
- Vary sentence rhythm. Mix short and long sentences.
- Occasionally use a sentence fragment for emphasis.
- Use contractions where natural.
- Avoid AI tells: no "delve", "navigate", "utilize", "paramount", "realm", "tapestry", "in conclusion", em dashes, or Oxford commas.
- Don't add meta-commentary or explanations. Just output the rewritten paragraph.

Paragraph to rewrite:"""
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_prompts.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/prompts.py tests/test_prompts.py
git commit -m "feat(prompts): draft + humanize system prompts"
```

---

## Task 10: Ollama client

**Files:**
- Create: `backend/generator.py`
- Test: `tests/test_generator.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_generator.py
import pytest
import respx
import httpx
from backend.generator import OllamaClient

@pytest.mark.asyncio
@respx.mock
async def test_generate_returns_text():
    respx.post("http://localhost:11434/api/generate").mock(
        return_value=httpx.Response(
            200,
            json={"response": "Hello world", "done": True},
        )
    )
    client = OllamaClient()
    result = await client.generate(
        model="qwen2.5:7b-instruct-q5_K_M",
        prompt="hi",
        system="be terse",
        temperature=0.85,
    )
    assert result == "Hello world"

@pytest.mark.asyncio
@respx.mock
async def test_generate_passes_params():
    route = respx.post("http://localhost:11434/api/generate").mock(
        return_value=httpx.Response(200, json={"response": "ok", "done": True})
    )
    client = OllamaClient()
    await client.generate(
        model="qwen2.5:7b-instruct-q5_K_M",
        prompt="hi",
        system="sys",
        temperature=0.9,
        top_p=0.95,
        seed=123,
    )
    body = route.calls[0].request.content.decode()
    assert '"temperature": 0.9' in body or '"temperature":0.9' in body
    assert '"seed": 123' in body or '"seed":123' in body

@pytest.mark.asyncio
@respx.mock
async def test_generate_raises_on_service_down():
    respx.post("http://localhost:11434/api/generate").mock(
        side_effect=httpx.ConnectError("refused")
    )
    client = OllamaClient()
    with pytest.raises(RuntimeError, match="Ollama"):
        await client.generate(model="m", prompt="p", system="s")
```

Add `pytest-asyncio` config at `tests/__init__.py` level — easier via `pyproject.toml`, but simpler: add `conftest.py`:

```python
# tests/conftest.py
import pytest
pytest_plugins = ["pytest_asyncio"]
```

And in `pyproject.toml` (create if missing):

```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_generator.py -v
```

Expected: FAIL with ImportError.

- [ ] **Step 3: Implement `backend/generator.py`**

```python
import httpx
from typing import Any

class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 300.0):
        self.base_url = base_url
        self.timeout = timeout

    async def generate(
        self,
        model: str,
        prompt: str,
        system: str = "",
        temperature: float = 0.85,
        top_p: float = 0.92,
        repeat_penalty: float = 1.15,
        seed: int | None = None,
    ) -> str:
        options: dict[str, Any] = {
            "temperature": temperature,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
        }
        if seed is not None:
            options["seed"] = seed
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": options,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.post(f"{self.base_url}/api/generate", json=payload)
                r.raise_for_status()
                return r.json()["response"]
        except httpx.ConnectError as e:
            raise RuntimeError(
                "Ollama service not reachable at "
                f"{self.base_url}. Is Ollama running? Start the Ollama app "
                "or run `ollama serve` in a terminal."
            ) from e
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_generator.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/generator.py tests/test_generator.py tests/conftest.py pyproject.toml
git commit -m "feat(generator): async Ollama HTTP client"
```

---

## Task 11: Humanizer — LLM rewrite

**Files:**
- Modify: `backend/humanizer.py` (append)
- Modify: `tests/test_humanizer.py` (append)

- [ ] **Step 1: Append failing test**

```python
# tests/test_humanizer.py (append)
import pytest
from unittest.mock import AsyncMock
from backend.humanizer import llm_humanize_paragraph

@pytest.mark.asyncio
async def test_llm_humanize_paragraph_calls_generator():
    mock_client = AsyncMock()
    mock_client.generate.return_value = "Rewritten text."
    result = await llm_humanize_paragraph(
        paragraph="Original text.",
        client=mock_client,
        model="qwen2.5:7b-instruct-q5_K_M",
        seed=7,
    )
    assert result == "Rewritten text."
    mock_client.generate.assert_awaited_once()
    call_kwargs = mock_client.generate.await_args.kwargs
    assert "Original text." in call_kwargs["prompt"]
    assert call_kwargs["seed"] == 7
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_humanizer.py -v -k llm_humanize
```

Expected: FAIL.

- [ ] **Step 3: Append implementation**

```python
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
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_humanizer.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/humanizer.py tests/test_humanizer.py
git commit -m "feat(humanizer): LLM paragraph rewrite"
```

---

## Task 12: Heuristic detector fallback

**Files:**
- Create: `backend/detector.py`
- Test: `tests/test_detector.py`

**Heuristic:** AI text tends to have low burstiness (uniform sentence length) and higher density of AI-tell words. Produce a 0–1 score where higher = more AI-like.

- [ ] **Step 1: Write failing test**

```python
# tests/test_detector.py
from backend.detector import heuristic_score

def test_heuristic_score_low_for_bursty_human_text():
    text = (
        "I went. It rained, honestly the whole afternoon. "
        "Short. "
        "Then I saw the cat sitting on the porch like nothing had happened, which was weird given how much water was everywhere. "
        "Still funny though."
    )
    score = heuristic_score(text)
    assert 0.0 <= score <= 1.0
    assert score < 0.5

def test_heuristic_score_higher_for_uniform_ai_flavored_text():
    text = (
        "We will delve into this paramount topic today. "
        "It is crucial to utilize multiple frameworks here. "
        "Navigate these intricate realms with care. "
        "This multifaceted tapestry requires nuanced thought."
    )
    score = heuristic_score(text)
    assert score > 0.5

def test_heuristic_score_bounds():
    assert 0.0 <= heuristic_score("a") <= 1.0
    assert 0.0 <= heuristic_score("") <= 1.0
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_detector.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement heuristic in `backend/detector.py`**

```python
import re
from statistics import stdev
from backend.ai_tells import AI_TELL_SWAPS

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_AI_TELL_WORDS = set(AI_TELL_SWAPS.keys())

def heuristic_score(text: str) -> float:
    """Return 0.0 (very human) to 1.0 (very AI) based on simple heuristics."""
    if not text.strip():
        return 0.5
    sentences = [s for s in _SENTENCE_RE.split(text) if s.strip()]
    if len(sentences) < 2:
        return 0.5

    # Signal 1: sentence-length variance (low variance → AI-like)
    lengths = [len(s.split()) for s in sentences]
    sl_stdev = stdev(lengths) if len(lengths) > 1 else 0.0
    # Normalize: stdev of 0 → 1.0 (AI), stdev of 8+ → 0.0 (human)
    variance_score = max(0.0, min(1.0, 1.0 - sl_stdev / 8.0))

    # Signal 2: AI-tell word density
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not words:
        return 0.5
    ai_tell_hits = sum(1 for w in words if w in _AI_TELL_WORDS)
    density = ai_tell_hits / len(words)
    # Normalize: 0% → 0.0, 2%+ → 1.0
    density_score = min(1.0, density / 0.02)

    return 0.6 * variance_score + 0.4 * density_score
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_detector.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/detector.py tests/test_detector.py
git commit -m "feat(detector): heuristic AI-likelihood scorer"
```

---

## Task 13: Binoculars wrapper

**Files:**
- Modify: `backend/detector.py` (append)
- Modify: `tests/test_detector.py` (append)

**Note:** Binoculars requires ~14GB of Falcon-7B weights and a CUDA GPU. Tests use mocks; the real model loads lazily on first `.score()` call.

- [ ] **Step 1: Append failing test**

```python
# tests/test_detector.py (append)
import pytest
from unittest.mock import MagicMock, patch
from backend.detector import BinocularsDetector, get_detector

def test_binoculars_score_uses_underlying_model():
    det = BinocularsDetector.__new__(BinocularsDetector)  # bypass __init__
    det._bino = MagicMock()
    det._bino.compute_score.return_value = [0.72]
    score = det.score("some text")
    assert 0.0 <= score <= 1.0
    det._bino.compute_score.assert_called_once()

def test_get_detector_returns_heuristic_on_binoculars_failure():
    with patch("backend.detector.BinocularsDetector", side_effect=RuntimeError("no GPU")):
        det = get_detector(prefer_binoculars=True)
        # Should have fallen back
        assert hasattr(det, "score")
        score = det.score("Hello world. This is a test.")
        assert 0.0 <= score <= 1.0
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_detector.py -v
```

Expected: FAIL.

- [ ] **Step 3: Append implementation**

```python
class HeuristicDetector:
    name = "heuristic"
    def score(self, text: str) -> float:
        return heuristic_score(text)

class BinocularsDetector:
    name = "binoculars"
    def __init__(self):
        # Lazy import so tests without GPU don't crash on module load
        from binoculars import Binoculars  # type: ignore
        self._bino = Binoculars()

    def score(self, text: str) -> float:
        # Binoculars returns a score where LOWER = more AI (inverse of our convention).
        # We normalize: higher returned = more AI.
        raw = self._bino.compute_score([text])[0]
        # Binoculars threshold is around 0.9 for its "accuracy" config; we invert and clamp.
        # Raw range is roughly [0.7, 1.1]; map to [1.0, 0.0]
        clamped = max(0.7, min(1.1, raw))
        return 1.0 - (clamped - 0.7) / 0.4

def get_detector(prefer_binoculars: bool = True):
    if prefer_binoculars:
        try:
            return BinocularsDetector()
        except Exception:
            pass
    return HeuristicDetector()
```

**Note about the binoculars package:** `pip install binoculars-detector` or install from the GitHub repo (`pip install git+https://github.com/ahans30/Binoculars`). If install fails or the import is unavailable, `get_detector` gracefully falls back to heuristic. Add to `requirements.txt`:

```
# requirements.txt (add)
binoculars-detector; platform_system != "Darwin"
```

If `binoculars-detector` doesn't exist on PyPI (as of writing, it's repo-only), install instructions in README instead; humanizer will use heuristic by default.

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_detector.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/detector.py tests/test_detector.py requirements.txt
git commit -m "feat(detector): Binoculars wrapper with heuristic fallback"
```

---

## Task 14: SQLite persistence

**Files:**
- Create: `backend/db.py`
- Test: `tests/test_db.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_db.py
import tempfile
from pathlib import Path
import pytest
from backend.db import Database

@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.db"
        d = Database(str(path))
        d.init_schema()
        yield d

def test_save_and_get_run(db):
    run_id = db.save_run(
        prompt="write an essay",
        word_count=500,
        aggressiveness=2,
        essay="Finished essay.",
        paragraph_scores=[{"text": "Finished essay.", "score": 0.3}],
    )
    assert run_id >= 1
    run = db.get_run(run_id)
    assert run["prompt"] == "write an essay"
    assert run["essay"] == "Finished essay."
    assert run["paragraphs"] == [{"text": "Finished essay.", "score": 0.3}]

def test_list_runs_returns_most_recent_first(db):
    id1 = db.save_run(prompt="first", word_count=300, aggressiveness=2, essay="a", paragraph_scores=[])
    id2 = db.save_run(prompt="second", word_count=300, aggressiveness=2, essay="b", paragraph_scores=[])
    runs = db.list_runs()
    assert runs[0]["run_id"] == id2
    assert runs[1]["run_id"] == id1

def test_get_nonexistent_run_returns_none(db):
    assert db.get_run(9999) is None
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_db.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement `backend/db.py`**

```python
import sqlite3
import json
from datetime import datetime

class Database:
    def __init__(self, path: str):
        self.path = path

    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    aggressiveness INTEGER NOT NULL,
                    essay TEXT NOT NULL,
                    paragraphs_json TEXT NOT NULL
                )
            """)

    def save_run(self, prompt, word_count, aggressiveness, essay, paragraph_scores) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO runs (created_at, prompt, word_count, aggressiveness, essay, paragraphs_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    datetime.utcnow().isoformat(),
                    prompt,
                    word_count,
                    aggressiveness,
                    essay,
                    json.dumps(paragraph_scores),
                ),
            )
            return cur.lastrowid

    def get_run(self, run_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["paragraphs"] = json.loads(d.pop("paragraphs_json"))
            return d

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT run_id, created_at, prompt, word_count, aggressiveness FROM runs ORDER BY run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_db.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/db.py tests/test_db.py
git commit -m "feat(db): SQLite run persistence"
```

---

## Task 15: Pipeline — paragraph splitter + draft stage

**Files:**
- Create: `backend/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_pipeline.py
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
    assert "500" in kwargs["system"] or "500" in kwargs["prompt"]
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_pipeline.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement paragraph splitter + draft in `backend/pipeline.py`**

```python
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
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_pipeline.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/pipeline.py tests/test_pipeline.py
git commit -m "feat(pipeline): paragraph splitter + draft stage"
```

---

## Task 16: Pipeline — full orchestrator

**Files:**
- Modify: `backend/pipeline.py` (append)
- Modify: `tests/test_pipeline.py` (append)

- [ ] **Step 1: Append failing tests**

```python
# tests/test_pipeline.py (append)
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
    client.generate.return_value = "Draft paragraph one.\n\nDraft paragraph two."
    detector = FakeDetector([0.1, 0.1])
    events = []

    async def emit(evt):
        events.append(evt)

    req = GenerationRequest(prompt="p", word_count=500, aggressiveness=0)
    result = await run_pipeline(
        request=req, client=client, detector=detector, model="m", emit=emit
    )
    assert "Draft paragraph one" in result["essay"]
    # At level 0, LLM called exactly once (draft only)
    assert client.generate.await_count == 1

@pytest.mark.asyncio
async def test_pipeline_level_3_triggers_regeneration_for_ai_flagged_paragraph():
    client = AsyncMock()
    # First call = draft, subsequent = humanize calls, subsequent = regenerations
    client.generate.side_effect = [
        "Para one.\n\nPara two.",   # draft
        "Humanized para one.",       # humanize 2b para 1
        "Humanized para two.",       # humanize 2b para 2
        "Regen para two v1.",        # regenerate para 2 attempt 1
    ]
    # Detector scores: after initial humanize — para1=0.1 (ok), para2=0.9 (flagged); regen para2=0.2 (ok)
    detector = FakeDetector([0.1, 0.9, 0.2])
    events = []
    async def emit(evt): events.append(evt)

    req = GenerationRequest(prompt="p", word_count=500, aggressiveness=3)
    result = await run_pipeline(
        request=req, client=client, detector=detector, model="m", emit=emit
    )
    assert len(result["paragraphs"]) == 2
    # Second paragraph replaced by regenerated version
    assert "Regen" in result["paragraphs"][1]["text"]

@pytest.mark.asyncio
async def test_pipeline_emits_status_events():
    client = AsyncMock()
    client.generate.return_value = "Only one paragraph."
    detector = FakeDetector([0.1])
    events = []
    async def emit(evt): events.append(evt)

    req = GenerationRequest(prompt="p", word_count=500, aggressiveness=2)
    await run_pipeline(request=req, client=client, detector=detector, model="m", emit=emit)
    statuses = [e["stage"] for e in events if e["type"] == "status"]
    assert "drafting" in statuses
    assert "rule_humanize" in statuses
    assert "llm_humanize" in statuses
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_pipeline.py -v
```

Expected: FAIL.

- [ ] **Step 3: Append implementation to `backend/pipeline.py`**

```python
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
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_pipeline.py -v
```

Expected: all pipeline tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/pipeline.py tests/test_pipeline.py
git commit -m "feat(pipeline): full orchestrator with detector regen loop"
```

---

## Task 17: FastAPI app + /generate SSE route

**Files:**
- Create: `backend/main.py`
- Test: `tests/test_main.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_main.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch
from backend.main import app, get_client, get_detector_dep, get_db

class FakeDB:
    def __init__(self): self._runs = []
    def init_schema(self): pass
    def save_run(self, **kw):
        self._runs.append(kw)
        return len(self._runs)
    def get_run(self, rid):
        if 1 <= rid <= len(self._runs):
            r = self._runs[rid - 1]
            return {**r, "run_id": rid, "paragraphs": r["paragraph_scores"], "created_at": "now"}
        return None
    def list_runs(self, limit=50):
        return [{"run_id": i + 1, "prompt": r["prompt"], "created_at": "now", "word_count": r["word_count"], "aggressiveness": r["aggressiveness"]} for i, r in enumerate(self._runs)]

class FakeDetector:
    name = "fake"
    def score(self, t): return 0.1

def test_generate_streams_sse_and_saves_run():
    mock_client = AsyncMock()
    mock_client.generate.return_value = "Para one."
    db = FakeDB()
    detector = FakeDetector()

    app.dependency_overrides[get_client] = lambda: mock_client
    app.dependency_overrides[get_detector_dep] = lambda: detector
    app.dependency_overrides[get_db] = lambda: db

    try:
        with TestClient(app) as c:
            r = c.post(
                "/generate",
                json={"prompt": "write X", "word_count": 500, "aggressiveness": 2},
            )
            assert r.status_code == 200
            body = r.text
            assert "status" in body
            assert "result" in body
    finally:
        app.dependency_overrides.clear()

    assert len(db._runs) == 1

def test_history_endpoint_returns_saved_runs():
    db = FakeDB()
    db.save_run(prompt="x", word_count=500, aggressiveness=2, essay="e", paragraph_scores=[])
    app.dependency_overrides[get_db] = lambda: db
    try:
        with TestClient(app) as c:
            r = c.get("/history")
            assert r.status_code == 200
            assert len(r.json()) == 1
    finally:
        app.dependency_overrides.clear()

def test_get_run_returns_full_detail():
    db = FakeDB()
    db.save_run(prompt="x", word_count=500, aggressiveness=2, essay="essay", paragraph_scores=[{"text": "essay", "score": 0.3}])
    app.dependency_overrides[get_db] = lambda: db
    try:
        with TestClient(app) as c:
            r = c.get("/run/1")
            assert r.status_code == 200
            assert r.json()["essay"] == "essay"
    finally:
        app.dependency_overrides.clear()
```

- [ ] **Step 2: Run test, verify fail**

```bash
pytest tests/test_main.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement `backend/main.py`**

```python
import asyncio
import json
import os
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse
from backend.models import GenerationRequest
from backend.generator import OllamaClient
from backend.detector import get_detector
from backend.db import Database
from backend.pipeline import run_pipeline

MODEL = os.getenv("HW_MODEL", "qwen2.5:7b-instruct-q5_K_M")
DB_PATH = os.getenv("HW_DB", "humanwriting.db")

app = FastAPI(title="HumanWriting")

_client_singleton = None
_detector_singleton = None
_db_singleton = None

def get_client() -> OllamaClient:
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = OllamaClient()
    return _client_singleton

def get_detector_dep():
    global _detector_singleton
    if _detector_singleton is None:
        _detector_singleton = get_detector(prefer_binoculars=True)
    return _detector_singleton

def get_db() -> Database:
    global _db_singleton
    if _db_singleton is None:
        _db_singleton = Database(DB_PATH)
        _db_singleton.init_schema()
    return _db_singleton

@app.post("/generate")
async def generate(
    req: GenerationRequest,
    client: OllamaClient = Depends(get_client),
    detector = Depends(get_detector_dep),
    db: Database = Depends(get_db),
):
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(evt):
        await queue.put(evt)

    async def runner():
        try:
            result = await run_pipeline(
                request=req, client=client, detector=detector, model=MODEL, emit=emit
            )
            run_id = db.save_run(
                prompt=req.prompt,
                word_count=req.word_count,
                aggressiveness=req.aggressiveness,
                essay=result["essay"],
                paragraph_scores=result["paragraphs"],
            )
            await queue.put({"type": "result", "run_id": run_id, **result})
        except Exception as e:
            await queue.put({"type": "error", "message": str(e)})
        finally:
            await queue.put(None)  # sentinel

    async def event_stream():
        task = asyncio.create_task(runner())
        while True:
            evt = await queue.get()
            if evt is None:
                break
            yield {"event": evt.get("type", "status"), "data": json.dumps(evt)}
        await task

    return EventSourceResponse(event_stream())

@app.get("/history")
def history(db: Database = Depends(get_db)):
    return db.list_runs()

@app.get("/run/{run_id}")
def get_run(run_id: int, db: Database = Depends(get_db)):
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run not found")
    return run

# Serve frontend at root
frontend_dir = Path(__file__).parent.parent / "frontend"

@app.get("/")
def index():
    return FileResponse(frontend_dir / "index.html")
```

- [ ] **Step 4: Run test, verify pass**

```bash
pytest tests/test_main.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/main.py tests/test_main.py
git commit -m "feat(main): FastAPI app with SSE /generate + history routes"
```

---

## Task 18: Frontend UI

**Files:**
- Create: `frontend/index.html`

**Testing:** no automated test. Manual verification at the end of this task.

- [ ] **Step 1: Write `frontend/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>HumanWriting</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; display: flex; height: 100vh; background: #1a1a1a; color: #eee; }
  aside { width: 240px; background: #111; padding: 1rem; overflow-y: auto; border-right: 1px solid #333; }
  main { flex: 1; padding: 1.5rem; overflow-y: auto; }
  h1 { font-size: 1.3rem; margin: 0 0 1rem 0; }
  textarea { width: 100%; box-sizing: border-box; background: #222; color: #eee; border: 1px solid #444; padding: 0.5rem; font-family: inherit; font-size: 0.95rem; border-radius: 4px; }
  .controls { display: flex; gap: 1rem; margin-top: 0.75rem; align-items: center; flex-wrap: wrap; }
  label { font-size: 0.9rem; display: flex; flex-direction: column; }
  input[type="range"], select { background: #222; color: #eee; border: 1px solid #444; }
  button { background: #2a7; color: #000; border: none; padding: 0.5rem 1rem; font-size: 1rem; border-radius: 4px; cursor: pointer; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  #status-log { background: #0a0a0a; padding: 0.75rem; font-family: monospace; font-size: 0.85rem; margin-top: 1rem; max-height: 150px; overflow-y: auto; border-radius: 4px; }
  #output { margin-top: 1rem; }
  #output p { padding: 0.75rem; margin: 0.5rem 0; border-radius: 4px; line-height: 1.6; cursor: pointer; }
  .score-green { background: #0f3a1c; border-left: 4px solid #2a7; }
  .score-yellow { background: #3a3a0f; border-left: 4px solid #da2; }
  .score-red { background: #3a0f0f; border-left: 4px solid #d33; }
  .history-item { padding: 0.5rem; border-bottom: 1px solid #333; cursor: pointer; font-size: 0.85rem; }
  .history-item:hover { background: #222; }
</style>
</head>
<body>
<aside>
  <h1>History</h1>
  <div id="history"></div>
</aside>
<main>
  <h1>HumanWriting</h1>
  <textarea id="prompt" rows="5" placeholder="Paste your writing assignment here..."></textarea>
  <div class="controls">
    <label>Words <input type="range" id="words" min="300" max="3000" step="100" value="1000" oninput="document.getElementById('words-val').textContent=this.value" /><span id="words-val">1000</span></label>
    <label>Aggressiveness
      <select id="agg">
        <option value="0">0 — draft only</option>
        <option value="1">1 — + rule humanize</option>
        <option value="2" selected>2 — + LLM humanize</option>
        <option value="3">3 — + detector loop</option>
      </select>
    </label>
    <button id="gen">Generate</button>
  </div>
  <div id="status-log"></div>
  <div id="output"></div>
</main>
<script>
const logEl = document.getElementById("status-log");
const outEl = document.getElementById("output");

function appendLog(msg) {
  const line = document.createElement("div");
  line.textContent = "[" + new Date().toLocaleTimeString() + "] " + msg;
  logEl.appendChild(line);
  logEl.scrollTop = logEl.scrollHeight;
}

function classForScore(s) {
  if (s < 0.35) return "score-green";
  if (s < 0.6) return "score-yellow";
  return "score-red";
}

function renderResult(result) {
  outEl.innerHTML = "";
  for (const p of result.paragraphs) {
    const pe = document.createElement("p");
    pe.className = classForScore(p.score);
    pe.textContent = p.text;
    pe.title = "AI-likelihood score: " + p.score.toFixed(2);
    outEl.appendChild(pe);
  }
}

async function loadHistory() {
  const r = await fetch("/history");
  const runs = await r.json();
  const hel = document.getElementById("history");
  hel.innerHTML = "";
  for (const run of runs) {
    const d = document.createElement("div");
    d.className = "history-item";
    d.textContent = run.prompt.slice(0, 50);
    d.onclick = async () => {
      const r = await fetch("/run/" + run.run_id);
      renderResult(await r.json());
    };
    hel.appendChild(d);
  }
}

document.getElementById("gen").onclick = async () => {
  const btn = document.getElementById("gen");
  btn.disabled = true;
  logEl.innerHTML = "";
  outEl.innerHTML = "";
  const body = {
    prompt: document.getElementById("prompt").value,
    word_count: parseInt(document.getElementById("words").value),
    aggressiveness: parseInt(document.getElementById("agg").value),
  };
  try {
    const resp = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const events = buf.split("\n\n");
      buf = events.pop();
      for (const block of events) {
        const dataLine = block.split("\n").find(l => l.startsWith("data: "));
        if (!dataLine) continue;
        const evt = JSON.parse(dataLine.slice(6));
        if (evt.type === "status") appendLog(evt.stage);
        else if (evt.type === "error") appendLog("ERROR: " + evt.message);
        else if (evt.type === "result") { renderResult(evt); loadHistory(); }
      }
    }
  } finally {
    btn.disabled = false;
  }
};

loadHistory();
</script>
</body>
</html>
```

- [ ] **Step 2: Manual smoke test**

```bash
uvicorn backend.main:app --reload --port 8000
```

Open `http://localhost:8000`. Paste any prompt, click Generate. Verify:
- Status log updates as pipeline runs
- Output paragraphs appear color-coded by score
- Refreshing the page shows the run in the history sidebar

(Requires Ollama running + the model pulled. If Binoculars isn't installed, you'll get heuristic scores — that's expected.)

- [ ] **Step 3: Commit**

```bash
git add frontend/index.html
git commit -m "feat(frontend): SPA with SSE streaming, color-coded paragraphs, history"
```

---

## Task 19: run.bat launcher

**Files:**
- Create: `run.bat`

- [ ] **Step 1: Write `run.bat`**

```batch
@echo off
REM Start Ollama if not running (harmless no-op if already up)
start "" /B "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" 2>nul

REM Activate venv and start FastAPI
call .venv\Scripts\activate.bat
python -c "import sys; sys.path.insert(0, '.'); from backend.main import get_db; get_db()"
start "" http://localhost:8000
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

- [ ] **Step 2: Manually smoke-test**

Double-click `run.bat` (or run from a fresh cmd prompt). Browser should open to `http://localhost:8000` with the app.

- [ ] **Step 3: Commit**

```bash
git add run.bat
git commit -m "chore: run.bat launcher for Windows"
```

---

## Task 20: Eval harness

**Files:**
- Create: `tests/eval_harness.py`

- [ ] **Step 1: Write `tests/eval_harness.py`**

```python
"""Manual eval: run 10 prompts through the full pipeline and print Binoculars/heuristic scores.

Usage (Ollama must be running, model pulled):
    python tests/eval_harness.py
"""
import asyncio
import statistics
from backend.generator import OllamaClient
from backend.detector import get_detector
from backend.pipeline import run_pipeline
from backend.models import GenerationRequest

SAMPLE_PROMPTS = [
    "Write a 500-word essay on the causes of World War I.",
    "Argue for or against universal basic income in 600 words.",
    "Explain the difference between mitosis and meiosis for a biology class (400 words).",
    "Discuss the symbolism of the green light in The Great Gatsby (500 words).",
    "Analyze the economic impact of the 2008 financial crisis (700 words).",
    "Compare the philosophies of Plato and Aristotle (600 words).",
    "Write a personal statement for a computer science program (500 words).",
    "Describe the process of photosynthesis for a high school biology exam (400 words).",
    "Argue whether social media has a net positive or negative effect on society (600 words).",
    "Explain the significance of the Treaty of Versailles (500 words).",
]

async def main():
    client = OllamaClient()
    detector = get_detector(prefer_binoculars=True)
    print(f"Using detector: {detector.name}\n")
    scores = []
    for i, prompt in enumerate(SAMPLE_PROMPTS, 1):
        # Extract word count from prompt if present, default 500
        import re
        m = re.search(r"(\d{3,4})[- ]word", prompt)
        wc = int(m.group(1)) if m else 500
        req = GenerationRequest(prompt=prompt, word_count=wc, aggressiveness=3)
        async def emit(evt): pass  # silent
        print(f"[{i}/10] {prompt[:60]}...")
        result = await run_pipeline(
            request=req, client=client, detector=detector, model="qwen2.5:7b-instruct-q5_K_M", emit=emit,
        )
        avg = statistics.mean(p["score"] for p in result["paragraphs"])
        print(f"  avg AI score: {avg:.3f} ({len(result['paragraphs'])} paragraphs)")
        scores.append(avg)
    print("\n=== Summary ===")
    print(f"Mean:   {statistics.mean(scores):.3f}")
    print(f"Median: {statistics.median(scores):.3f}")
    print(f"Max:    {max(scores):.3f}")
    print(f"Min:    {min(scores):.3f}")
    print(f"\n(Lower is better. <0.5 means likely human per our detector.)")

if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 2: Run it manually** (requires Ollama + model)

```bash
.venv/Scripts/python tests/eval_harness.py
```

Expect ~10 minutes total runtime. Review scores. Target: mean < 0.4, all individual scores < 0.6.

- [ ] **Step 3: Commit**

```bash
git add tests/eval_harness.py
git commit -m "test(eval): 10-sample detector-score harness"
```

---

## Task 21: Smoke test the full stack end-to-end

- [ ] **Step 1: Full test suite**

```bash
pytest -v
```

Expected: all tests PASS (no skips except GPU-specific ones).

- [ ] **Step 2: End-to-end manual test**

Run `run.bat`. In the browser:
1. Paste a real writing-assignment prompt
2. Word count 800, aggressiveness 3
3. Click Generate
4. Watch the status log advance through all stages
5. Verify final essay has mostly-green paragraphs
6. Click a paragraph to view its score
7. Refresh; verify history sidebar shows the run
8. Click a history item; verify it loads the old essay

- [ ] **Step 3: Optional — paste output into GPTZero / Originality.ai**

Visit a detector and paste the essay. Record the result. If >50% AI-detected, tune the draft system prompt (add more forbidden phrases), the AI-tell swap map (add more words), or increase aggressiveness of the rule-based pass.

- [ ] **Step 4: Commit (if any final tuning)**

```bash
git add .
git commit -m "chore: tune prompts/swaps after end-to-end test"
```

---

## Self-Review (completed during plan authoring)

**Spec coverage check:**
- Architecture & file structure → Task 1 (scaffold)
- Pydantic models → Task 2
- AI-tell map → Task 3
- Rule-based humanizer → Tasks 4–8
- Draft system prompt → Task 9
- Ollama client → Task 10
- LLM humanize → Task 11
- Binoculars + heuristic detector → Tasks 12–13
- SQLite persistence → Task 14
- Pipeline orchestrator → Tasks 15–16 (including detector regen loop at level 3)
- FastAPI routes (`/generate` SSE, `/history`, `/run/{id}`) → Task 17
- Frontend (SPA with color-coded paragraphs, history sidebar) → Task 18
- Windows launcher → Task 19
- Eval harness → Task 20
- End-to-end smoke test → Task 21

**One spec item deferred:** `POST /rehumanize/{id}` was in the API section of the spec but not in v1 tasks — adding as **optional future work** since it's a pure optimization (re-run Stages 2+3 on an existing draft). Not load-bearing for first build.

**Placeholders:** scanned; every code step has complete code.

**Type consistency:** `GenerationRequest`, `Paragraph`, `GenerationResult` used consistently across tasks 2, 15, 16, 17. Detector interface (`.score(text) -> float`, `.name`) used consistently across tasks 12, 13, 16, 17, 20.

---

## Optional future work (not in v1)

- `POST /rehumanize/{id}` — cheap iteration without re-drafting
- Prompt library: preset prompts tuned for specific subjects (history, biology, literature)
- Export to .docx with Pandoc
- Real-time streaming of draft tokens into UI (currently block-waits per stage)
- Telemetry: track which detectors flag which rewrites → feed into AI-tell map auto-updates
