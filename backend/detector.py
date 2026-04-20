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
    variance_score = max(0.0, min(1.0, 1.0 - sl_stdev / 8.0))

    # Signal 2: AI-tell word density
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not words:
        return 0.5
    ai_tell_hits = sum(1 for w in words if w in _AI_TELL_WORDS)
    density = ai_tell_hits / len(words)
    density_score = min(1.0, density / 0.02)

    return 0.6 * variance_score + 0.4 * density_score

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
        # Binoculars raw output: lower = more AI. Raw range is roughly [0.7, 1.1].
        # We invert and normalize to [0.0 human, 1.0 AI].
        raw = self._bino.compute_score([text])[0]
        clamped = max(0.7, min(1.1, raw))
        return 1.0 - (clamped - 0.7) / 0.4

def get_detector(prefer_binoculars: bool = True):
    if prefer_binoculars:
        try:
            return BinocularsDetector()
        except Exception:
            pass
    return HeuristicDetector()
