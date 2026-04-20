"""Manual eval: run 10 prompts through the full pipeline and print detector scores.

Usage (Ollama must be running, model pulled):
    .venv/Scripts/python tests/eval_harness.py
"""
import asyncio
import re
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
        m = re.search(r"(\d{3,4})[- ]word", prompt)
        wc = int(m.group(1)) if m else 500
        req = GenerationRequest(prompt=prompt, word_count=wc, aggressiveness=3)
        async def emit(evt): pass
        print(f"[{i}/10] {prompt[:60]}...")
        result = await run_pipeline(
            request=req, client=client, detector=detector,
            model="qwen2.5:7b-instruct-q5_K_M", emit=emit,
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
