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
