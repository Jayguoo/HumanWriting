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
