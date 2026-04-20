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
