"""Smoke tests for the four goals: library import, terminal mode, Chainlit handlers."""

import builtins
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"

# utilities.pdf needs PyMuPDF, which isn't installed yet (see TODO: fitz is the wrong package).
LIBRARY_MODULES = sorted(
    ".".join(p.relative_to(SRC_DIR).with_suffix("").parts).removesuffix(".__init__")
    for p in (SRC_DIR / "ragsuite").rglob("*.py")
    if p.name != "pdf.py" and "api" not in p.parts
)


def test_library_imports_without_side_effects(proj_dir):
    """Importing every module must not read the config, create directories or attach log handlers."""
    code = (
        "import importlib, json, logging, sys\n"
        "for m in json.loads(sys.argv[1]): importlib.import_module(m)\n"
        "from ragsuite.core.config import load_conf\n"
        "print(json.dumps([load_conf.cache_info().currsize, len(logging.getLogger('ragsuite').handlers)]))\n"
    )
    before = sorted(p.name for p in proj_dir.iterdir())
    out = subprocess.run(
        [sys.executable, "-c", code, json.dumps(LIBRARY_MODULES)],
        cwd=proj_dir, env={"PYTHONPATH": str(SRC_DIR), "PROJ_DIR": str(proj_dir), "PATH": ""},
        capture_output=True, text=True, check=True,
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [0, 0]
    assert sorted(p.name for p in proj_dir.iterdir()) == before


class FakeEngine:
    def __init__(self):
        self.queries = []
        self.doc_retriever = self

    def generate_answer(self, query):
        self.queries.append(query)
        return f"**answer** to {query}"

    def add_docs(self, docs, do_split=False):
        self.added = (docs, do_split)


def test_terminal_mode_answers_until_ctrl_c(monkeypatch, capsys):
    app = importlib.import_module("app")
    inputs = iter(["", "What is RAG?"])

    def fake_input(prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", fake_input)
    engine = FakeEngine()

    app.run_terminal_mode(engine)

    assert engine.queries == ["What is RAG?"]
    out = capsys.readouterr().out
    assert "answer" in out and "Exiting" in out


@pytest.fixture
def app_cl(monkeypatch):
    # Chainlit reads .chainlit/config.toml from the working directory on import.
    monkeypatch.chdir(SRC_DIR.parent)
    return importlib.import_module("app_cl")


def test_chainlit_uploads_cite_the_uploaded_name(app_cl, tmp_path):
    stored = tmp_path / "3f2b-uuid.txt"
    stored.write_text("uploaded text", encoding="utf-8")

    [doc] = app_cl._load_uploads({str(stored): "notes.txt"})

    assert doc.metadata["source"] == "notes.txt"


def test_chainlit_first_upload_builds_the_engine_then_adds(app_cl, monkeypatch, tmp_path):
    stored = tmp_path / "upload.txt"
    stored.write_text("uploaded text", encoding="utf-8")
    built = {}

    def fake_build(docs, chroma_index_dir):
        built.update(docs=docs, index_dir=chroma_index_dir)
        return FakeEngine()

    monkeypatch.setattr(app_cl, "build_rag_engine", fake_build)

    engine = app_cl._index_files({str(stored): "a.txt"}, None, str(tmp_path / "idx"))
    assert built["index_dir"] == str(tmp_path / "idx")
    assert built["docs"][0].metadata["source"] == "a.txt"

    same = app_cl._index_files({str(stored): "b.txt"}, engine, str(tmp_path / "idx"))
    assert same is engine
    assert engine.added[0][0].metadata["source"] == "b.txt" and engine.added[1] is True
