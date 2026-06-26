import asyncio
import json
import os
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse
from backend.models import GenerationRequest, HumanizeRequest
from backend.generator import OllamaClient
from backend.openrouter_client import OpenRouterClient
from backend.detector import get_detector
from backend.db import Database
from backend.pipeline import run_pipeline, run_humanize

MODEL = os.getenv("HW_MODEL", "qwen2.5:7b-instruct-q5_K_M")
DB_PATH = os.getenv("HW_DB", "humanwriting.db")
OR_MODEL = os.getenv("HW_OR_MODEL", "qwen/qwq-32b:free")

app = FastAPI(title="HumanWriting")

_client_singleton = None
_detector_singleton = None
_db_singleton = None

_openrouter_clients: dict[str, OpenRouterClient] = {}

def get_or_client(api_key: str) -> OpenRouterClient:
    if api_key not in _openrouter_clients:
        _openrouter_clients[api_key] = OpenRouterClient(api_key=api_key)
    return _openrouter_clients[api_key]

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
    active_model = MODEL

    async def emit(evt):
        await queue.put(evt)

    async def runner():
        nonlocal active_model
        try:
            if req.provider == "openrouter":
                if not req.openrouter_key:
                    raise ValueError("OpenRouter API key is required when provider is 'openrouter'")
                or_client = get_or_client(req.openrouter_key)
                active_model = req.openrouter_model or OR_MODEL
                result = await run_pipeline(
                    request=req, client=or_client, detector=detector, model=active_model, emit=emit
                )
            else:
                result = await run_pipeline(
                    request=req, client=client, detector=detector, model=active_model, emit=emit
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
            await queue.put(None)

    async def event_stream():
        task = asyncio.create_task(runner())
        while True:
            evt = await queue.get()
            if evt is None:
                break
            yield {"event": evt.get("type", "status"), "data": json.dumps(evt)}
        await task

    return EventSourceResponse(event_stream())

@app.post("/humanize")
async def humanize(
    req: HumanizeRequest,
    client: OllamaClient = Depends(get_client),
    detector = Depends(get_detector_dep),
):
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(evt):
        await queue.put(evt)

    async def runner():
        try:
            result = await run_humanize(
                text=req.text,
                aggressiveness=req.aggressiveness,
                client=client,
                detector=detector,
                model=MODEL,
                emit=emit,
            )
            await queue.put({"type": "result", **result})
        except Exception as e:
            await queue.put({"type": "error", "message": str(e)})
        finally:
            await queue.put(None)

    async def event_stream():
        task = asyncio.create_task(runner())
        while True:
            evt = await queue.get()
            if evt is None:
                break
            yield {"event": evt.get("type", "status"), "data": json.dumps(evt)}
        await task

    return EventSourceResponse(event_stream())

@app.post("/openrouter/models")
async def openrouter_models(req: GenerationRequest):
    if not req.openrouter_key:
        raise HTTPException(status_code=400, detail="OpenRouter API key required")
    client = get_or_client(req.openrouter_key)
    models = await client.list_models()
    return {"models": models}

@app.get("/history")
def history(db: Database = Depends(get_db)):
    return db.list_runs()

@app.get("/run/{run_id}")
def get_run(run_id: int, db: Database = Depends(get_db)):
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run not found")
    return run

frontend_dir = Path(__file__).parent.parent / "frontend"

@app.get("/")
def index():
    return FileResponse(frontend_dir / "index.html")
