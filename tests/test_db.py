import tempfile
from pathlib import Path
import pytest
from backend.db import Database

@pytest.fixture
def db():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "test.db"
        d = Database(str(path))
        d.init_schema()
        yield d

def test_save_and_get_run(db):
    run_id = db.save_run(
        prompt="write an essay",
        word_count=500,
        aggressiveness=2,
        essay="Finished essay.",
        paragraph_scores=[{"text": "Finished essay.", "score": 0.3}],
    )
    assert run_id >= 1
    run = db.get_run(run_id)
    assert run["prompt"] == "write an essay"
    assert run["essay"] == "Finished essay."
    assert run["paragraphs"] == [{"text": "Finished essay.", "score": 0.3}]

def test_list_runs_returns_most_recent_first(db):
    id1 = db.save_run(prompt="first", word_count=300, aggressiveness=2, essay="a", paragraph_scores=[])
    id2 = db.save_run(prompt="second", word_count=300, aggressiveness=2, essay="b", paragraph_scores=[])
    runs = db.list_runs()
    assert runs[0]["run_id"] == id2
    assert runs[1]["run_id"] == id1

def test_get_nonexistent_run_returns_none(db):
    assert db.get_run(9999) is None
