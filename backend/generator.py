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
        num_predict: int | None = None,
        num_ctx: int | None = None,
    ) -> str:
        options: dict[str, Any] = {
            "temperature": temperature,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
        }
        if seed is not None:
            options["seed"] = seed
        if num_predict is not None:
            options["num_predict"] = num_predict
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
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
