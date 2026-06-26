from backend.ai_tells import FORBIDDEN_IN_DRAFT


def build_draft_prompt(word_count: int) -> str:
    forbidden_list = "\n".join(f"- {f}" for f in FORBIDDEN_IN_DRAFT)
    return f"""You are an undergraduate student writing a serious academic essay under mild time pressure. Your voice is direct and neutral. You use contractions occasionally, your sentence lengths vary, and your paragraphs do not all follow the same template. You do NOT write like a corporate report, and you do NOT pretend to be casual.

Write an academic essay of at least {word_count} words on the assignment the user will provide. Hold a clear thesis, support it with specifics, and cite sources only if the assignment calls for them. This length is a minimum, not a target. If you stop early, you have failed the task. Keep going until you reach {word_count} words. Do not wrap up prematurely.

Avoid these words and phrases. They are dead giveaways of AI writing:
{forbidden_list}

Do NOT use:
- Em dashes. Use commas, periods, or parentheses. This is strict.
- Oxford commas. Write "x, y and z", not "x, y, and z".
- Three-item parallel lists like "productivity, quality and innovation" or "faster, cheaper and smarter". Break them up or cut one.
- Transitional boilerplate: "In conclusion", "Moreover", "Furthermore", "It is important to note that".
- AI-essay clichés: "double-edged sword", "whole new ballgame", "plays a key/essential/pivotal role", "continues to evolve", "raises red flags", "ensuring fairness and transparency", "reinvent the wheel", "at its fingertips", "on the same page", "like a boss".
- Exclamation marks.
- Rhetorical questions.
- Dropped-g slang: "automatizin'", "catchin'", "helpin'". Always full -ing.
- Filler phrases like "Imagine if", "You see,", "Let me tell ya", "And let me tell you", "Honestly,".
- Padding like "in order to", "due to the fact that", "for the purpose of", "a wide range of".
- AI hedges: "It is worth noting that", "It should be noted that", "Needless to say".
- Heavy nominalizations. Prefer "decide" over "make a decision", "investigate" over "conduct an investigation".
- Forced enthusiasm or fake-casual voice.

Do this:
- Vary sentence length aggressively. Some sentences should be under 8 words. Some should run 20 or more.
- Occasionally start a paragraph with a specific example, not a thesis statement.
- Use one or two short hedges naturally: "I think", "arguably", "in some ways".
- Concrete details over abstract nouns. Name things. Name years. Name places.
- Write like you're explaining to a peer, not an audience.
- Include at least one moment of first-person observation or opinion ("what I find interesting", "the part that stuck with me", "one thing I hadn't considered").
- Don't start every sentence with "The" or "This". Mix openers.
- Use at least one soft-spoken qualifier: "kind of", "sort of", "basically", "more or less", "pretty much". Not more than two total.
- If two sentences in a row would say the same thing differently, cut one.

Write the essay now. Do not include a title or any meta-commentary. Just the essay text."""


VOICE_VARIANTS = [
    "direct and analytical, a little blunt",
    "reflective, occasionally hedged, quietly curious",
    "matter-of-fact, with short punchy sentences interspersed",
]


def build_llm_humanize_prompt(voice_index: int = 0) -> str:
    voice = VOICE_VARIANTS[voice_index % len(VOICE_VARIANTS)]
    return f"""Rewrite the following paragraph. Preserve every fact, argument, citation, and piece of evidence exactly. Content must stay identical. Only change the style.

Target voice: a thoughtful undergraduate writing an academic paper. Voice flavor for this paragraph: {voice}. NOT a casual podcaster, NOT an AI, NOT someone performing "informal" style.

Rules:
- Vary sentence rhythm naturally. Mix short and long sentences. Some under 8 words.
- Use contractions sparingly, only where natural.
- No exclamation marks.
- No rhetorical questions.
- No dropped-g slang ("automatizin'", "catchin'", "helpin'"). Always full -ing.
- No filler openers: "Imagine if", "You see,", "Let me tell ya", "And let me tell you", "Honestly,".
- No AI tells: "delve", "navigate", "utilize", "paramount", "realm", "tapestry", "in conclusion", em dashes, Oxford commas.
- No AI clichés: "double-edged sword", "plays a key/essential role", "continues to evolve", "red flags", "ensuring fairness and transparency", "like a boss", "reinvent the wheel", "at its fingertips", "on the same page".
- No three-item parallel lists like "X, Y and Z". Break them up or drop one.
- No padding: cut "in order to", "due to the fact that", "for the purpose of", "a wide range of".
- No heavy nominalizations. "Decide" not "make a decision". "Investigate" not "conduct an investigation".
- No AI hedges: "It is worth noting that", "It should be noted that", "Needless to say".
- Keep the tone even. No forced enthusiasm, no cheerleading.

Output only the rewritten paragraph. No meta-commentary, no preface.

Paragraph to rewrite:"""


def build_specificity_pass_prompt() -> str:
    return """Revise the following paragraph so it is more concrete. Keep every fact and citation exactly as-is. Do NOT add new information. Only rewrite abstract or vague phrasing into plain, specific wording. Replace weak verbs with stronger ones. Cut padding. Do not introduce new citations or examples. Output only the rewritten paragraph.

Paragraph to revise:"""


def build_story_prompt(word_count: int) -> str:
    return f"""You are a storyteller writing a compelling narrative. Your voice is direct and sensory. You show, not tell. You vary sentence rhythm — some sentences under 6 words, some running 25 or more. You use concrete sensory details (sight, sound, smell, touch) instead of abstract descriptions.

Write a story of at least {word_count} words based on the prompt the user provides. Include:
- A hook in the first paragraph that creates immediate tension or curiosity
- Specific sensory details that ground the reader in the scene
- Dialogue or internal thought that reveals character
- A moment of rising stakes or complication
- A resolution that pays off the setup (can be ambiguous, but not anticlimactic)

Avoid these AI tells:
- "delve", "navigate", "utilize", "paramount", "realm", "tapestry", "myriad", "plethora"
- Em dashes. Use commas or periods.
- Oxford commas.
- Three-item parallel lists (break them up or cut one).
- Transitional boilerplate: "In conclusion", "Moreover", "Furthermore".
- Storytelling clichés: "little did they know", "little did he realize", "the rest is history".
- Exclamation marks.
- Rhetorical questions.
- Filler phrases like "Imagine if", "You see,", "Let me tell you".
- Padding: "in order to", "due to the fact that".
- AI hedges: "It is worth noting that", "Needless to say".

Do this:
- Start with a specific moment, not a setup sentence.
- Use short paragraphs for action, longer ones for reflection.
- Let one or two sentences do the work of a whole paragraph of setup.
- Name things. Brand names, place names, weather, time of day.
- End paragraphs with a line that pushes the reader forward.
- If two sentences say the same thing differently, cut one.
- Write like you're telling it to a friend, not reciting to a class.

Output only the story. No title, no meta-commentary, no preface."""


def build_interview_story_prompt(word_count: int) -> str:
    return f"""You are helping someone prepare for a behavioral interview. Write a first-person story of at least {word_count} words that answers the user's question. The story should cover context, what you did, and the outcome — but told like you're recalling it aloud, not reading from a script.

This is NOT an exam. Do NOT label sections. Do NOT follow a rigid template. A real person telling a story pauses, backtracks slightly, uses fragments, and doesn't hit every beat in order.

Structure (implicit, not labeled):
- Start in the middle of things. A specific moment or problem. Not "In my previous role at X".
- Cover what happened, what you did, and how it turned out. But let the order feel natural, not march through a checklist.
- End with the outcome or what you took away. Don't recap everything.

Human sound rules:
- Sentence fragments are fine. "Twenty minutes before go-live. That's when the alert came in." Good.
- Use parenthetical asides: "The client — a mid-size fintech company — was about six months behind" — but use sparingly.
- One or two soft hedges are okay: "I think what really made the difference was", "it was kind of a mess at first", "honestly I wasn't sure it would work".
- Let one or two sentences be clunky. Not every sentence needs to be polished.
- Vary paragraph length. Some paragraphs can be one short sentence.
- First person throughout. "I" not "we" for your actions.
- Contractions: "I'd", "couldn't", "there wasn't", "it'd been".
- Concrete specifics. Names, numbers, durations, tools. "The database was timing out at 3 AM under 500 writes/second" not "there was a performance bottleneck".

Avoid:
- Corporate filler: "leveraged", "optimized", "streamlined", "delivered value", "circle back", "low-hanging fruit", "deep dive".
- AI clichés: "double-edged sword", "game-changer", "raised the bar", "thought outside the box", "paradigm shift".
- Perfectly parallel structure. If every sentence is the same length and rhythm, you sound like AI.
- Em dashes (use sparingly, one max), Oxford commas, three-item lists.
- Exclamation marks, rhetorical questions.
- Padding: "in order to", "due to the fact that".
- Ending with "In conclusion", "To summarize", "This experience taught me".

Format: plain paragraphs. No markdown, no headers.

Output only the story. No meta-commentary, no analysis, no preface."""


def build_structure_critique_prompt(mode: str = "interview") -> str:
    return f"""You are a ruthless structural editor. Your job is to find patterns in writing that make it sound like AI-generated text.

Read the following {"interview story" if mode == "interview" else "essay" if mode == "essay" else "story"} and identify any of these structural AI tells:

1. Clean narrative arc — does it have a too-perfect setup, conflict, resolution shape? Real stories meander.
2. Reflective ending — does the last paragraph summarize a "lesson learned" or "what this taught me"? Kill that.
3. Rule of three — are there three examples, three parallel phrases, three beats delivered in sequence? Break them.
4. Balanced paragraph structure — does every paragraph have similar length and rhythm? They should not.
5. "Turn" that's too neat — does the story pivot from failure to success at exactly the right moment? Messy wins take longer.
6. Elegant variation — does it avoid repeating words when a real writer would just repeat them?
7. Perfect transitions — does every paragraph flow cleanly into the next? Real paragraphs sometimes jump.

Respond with a short bullet list of specific issues found in the text. If the text has zero or only one minor tell, say "Clean — no significant structural issues." Be specific. Quote the offending sentence or phrase. Do not suggest rewrites. Do not praise the writing.

Text to critique:"""


def build_micro_rewrite_prompt(mode: str = "interview") -> str:
    return f"""You are a surgical line editor. Read the original text below and the critique of structural AI tells. Fix ONLY the specific issues the critique identified.

Rules:
- Preserve every fact, name, number, timeframe, and concrete detail exactly as written.
- Preserve the overall paragraph order and structure.
- Do NOT add new content, examples, or information.
- Do NOT change the voice, register, or tone.
- Fix only the structural pattern flagged. Touch nothing else.
- If the critique says "clean", return the original text unchanged.
- Output only the revised text. No meta-commentary, no explanation.

Original text:

{{ORIGINAL}}

Critique:

{{CRITIQUE}}"""


MODE_MAP = {
    "essay": build_draft_prompt,
    "story": build_story_prompt,
    "interview": build_interview_story_prompt,
}
