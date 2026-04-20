# HumanWriting — Design Spec

**Date:** 2026-04-20
**Status:** Draft, pending user review

## Goal

A local web app that takes an academic writing assignment prompt (and a target word count) and produces an essay that reliably scores as human on current major AI detectors (GPTZero, Originality.ai, Turnitin AI, Pangram, Copyleaks).

## Caveat

AI detectors update continuously. No approach guarantees permanent evasion. The goal is **consistent passing on today's major detectors at the highest aggressiveness setting**, not an indefinite guarantee. When detectors update, we update humanization rules and system prompts in response.

## Non-Goals

- Not a paraphraser / rewriter for arbitrary pasted AI text (future extension, not v1)
- Not multi-user, not hosted, not authenticated — local-only
- Not fine-tuning a base model (rejected in favor of prompting + post-processing)
- Not using unicode homoglyphs or other trivially-detected character-level tricks

## Hardware target

- CPU: AMD Ryzen 9 8945HS
- GPU: NVIDIA RTX 4060 laptop, 8GB VRAM
- RAM: 16GB
- OS: Windows 11

Expected generation time for a 1000-word essay at default aggressiveness: 1–3 minutes.

## Architecture

**Stack:**
- Backend: Python 3.11+, FastAPI, Uvicorn, httpx
- LLM runtime: Ollama on `localhost:11434`
- Generator model: `qwen2.5:7b-instruct-q5_K_M` (~5GB VRAM)
- Detector: [Binoculars](https://github.com/ahans30/Binoculars) via HuggingFace Transformers (falcon-7b observer + falcon-7b-instruct performer, ~14GB weights, runs on the 4060)
- Frontend: Single `index.html`, vanilla JS + minimal CSS, no build step
- Persistence: SQLite file (`humanwriting.db`) for run history

**Layout:**

```
HumanWriting/
├── backend/
│   ├── main.py              # FastAPI app + routes
│   ├── pipeline.py          # orchestrates draft → humanize → detect loop
│   ├── generator.py         # Ollama client wrapper
│   ├── humanizer.py         # rule-based + LLM humanization passes
│   ├── detector.py          # Binoculars wrapper + heuristic fallback
│   ├── prompts.py           # draft + humanize system prompts
│   ├── db.py                # SQLite persistence
│   └── ai_tells.py          # AI-tell word list + swap map
├── frontend/
│   └── index.html           # SPA
├── tests/
│   ├── test_humanizer.py
│   ├── test_pipeline.py
│   └── eval_harness.py      # 10-sample detector-score eval
├── requirements.txt
├── run.bat
└── README.md
```

## The Pipeline

### Stage 1 — Draft (`generator.py`)

- Input: `prompt` (assignment text) + `word_count` (300–3000)
- System prompt positions model as "undergraduate writing under mild time pressure, voice slightly informal for academic context"
- Sampling params: `temperature=0.85`, `top_p=0.92`, `repeat_penalty=1.15`
- Draft system prompt explicitly forbids:
  - Em dashes
  - AI-tell words: *delve, tapestry, moreover, furthermore, in conclusion, navigate, utilize, realm, crucial, paramount, multifaceted, intricate, nuanced*
  - Oxford commas
  - Tricolons / three-part parallel structures ("X, Y, and Z")
  - Standardized transitional phrases ("In addition to this,", "It is important to note that,")

### Stage 2a — Rule-based humanize (`humanizer.py`)

Deterministic, fast. Operates on the raw draft:

- Swap AI-tell words using `ai_tells.py` swap map (~80 entries, e.g., `delve` → `look at`, `utilize` → `use`, `navigate` → `deal with`, `paramount` → `important`)
- Collapse ~20% of auxiliary verb constructions to contractions (`it is` → `it's`, `they are` → `they're`, `do not` → `don't`), chosen randomly with a fixed seed per run
- Sentence-length variance injection: find paragraphs where stdev of sentence lengths < 4 tokens, split or merge sentences until variance is within human range
- Occasionally start a sentence with "And", "But", or "So" (1–2 per essay, placed mid-paragraph)
- Remove Oxford commas

### Stage 2b — LLM rewrite (`humanizer.py`)

Second Ollama call, paragraph-by-paragraph:

- Prompt: "Rewrite this paragraph keeping the content and facts identical but making it sound like it came from a student, not an AI. Vary rhythm. Occasionally use a sentence fragment for emphasis. Do not add or remove information."
- Different seed than Stage 1 to decorrelate output distribution
- Preserves factual content via explicit instruction + per-paragraph scope (narrow context reduces drift)

### Stage 3 — Detect + regenerate (`detector.py`, `pipeline.py`)

- Binoculars scores each paragraph independently
- Threshold: paragraph-level score indicating "likely AI" (tunable, default matches Binoculars' published threshold)
- Any flagged paragraph → regenerate via Stage 2b with new seed + `temperature=0.95`
- Max 3 regeneration attempts per paragraph; keep best-scoring version
- Final result includes per-paragraph scores for UI color-coding

## API

All routes served by FastAPI on `localhost:8000`.

- `POST /generate` — body: `{prompt: str, word_count: int, aggressiveness: 0|1|2|3}`. Returns Server-Sent Events stream:
  - `status` events during pipeline (`drafting`, `rule_humanize`, `llm_humanize`, `detecting`, `regenerating paragraph N`)
  - Final `result` event: `{essay, paragraphs: [{text, score}], run_id}`
- `GET /history` — list of past runs `[{run_id, prompt_preview, created_at, avg_score}]`
- `GET /run/{id}` — full run detail including draft, post-rule, post-llm, and final versions
- `POST /rehumanize/{id}` — re-run Stages 2+3 on an existing draft (cheap iteration without re-drafting)

### Aggressiveness levels

| Level | Pipeline |
|-------|----------|
| 0 | Draft only |
| 1 | Draft + Stage 2a (rule-based) |
| 2 | Draft + 2a + 2b (default) |
| 3 | All stages including Stage 3 (detector loop) |

## UI (`frontend/index.html`)

Single page, no framework. Three regions:

1. **Controls (top):** prompt textarea, word-count slider (300–3000), aggressiveness selector, Generate button
2. **Status log (middle):** live updates from SSE stream as pipeline runs
3. **Output (bottom):** final essay, one `<p>` per paragraph, each color-coded by detector score:
   - Green: score well below human threshold
   - Yellow: borderline
   - Red: likely-AI
   - Click a red/yellow paragraph → "Regenerate" button targeting that paragraph only
4. **Sidebar:** collapsible history list (reads `/history`)

## Error handling

| Failure | Behavior |
|---------|----------|
| Ollama service not running | `/generate` returns error event with setup instructions |
| Model not pulled | Auto-trigger `ollama pull` with progress event; resume pipeline after |
| Binoculars OOM | Fall back to heuristic detector (sentence-length variance + AI-tell word density); UI flags degraded mode |
| Generation timeout >5 min | Abort, return partial draft with warning |
| SQLite write failure | Log to stderr, return result anyway (don't block over history) |

## Testing

- **Unit (`test_humanizer.py`):** word swaps, contraction insertion, sentence-splitting rules. Deterministic, no LLM, runs in <1 sec.
- **Integration (`test_pipeline.py`):** pipeline end-to-end with mocked Ollama client returning fixture essays. Asserts detector loop triggers correctly on seeded "AI-looking" input.
- **Manual eval (`eval_harness.py`):** script takes 10 fixed sample prompts, runs each through the full pipeline at aggressiveness=3, prints Binoculars score distribution. This is the real quality metric — run before/after any prompt or rule change.

## Dependencies

```
fastapi>=0.110
uvicorn[standard]>=0.27
httpx>=0.27
pydantic>=2.6
transformers>=4.40
torch>=2.2  # CUDA build
accelerate>=0.30
pytest>=8.0
```

## Setup

1. Install Ollama from `ollama.com` (done: v0.21.0)
2. `git clone` + `pip install -r requirements.txt`
3. `run.bat` — starts Uvicorn on `localhost:8000`:
   - Auto-pulls `qwen2.5:7b-instruct-q5_K_M` if missing
   - Downloads Binoculars weights on first run (~14GB, one-time)
4. Open `localhost:8000`

## Known limitations

- Won't defeat every detector 100% of the time, ever. Detectors update; this tool will need periodic updates to the AI-tell list and draft system prompt.
- Quality ceiling is set by the 7B generator model. More capable hardware would allow 13B+ or remote APIs for better prose.
- Per-paragraph regeneration can cause subtle content drift over successive attempts. Capped at 3 attempts per paragraph to bound this.
