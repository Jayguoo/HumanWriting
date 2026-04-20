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
