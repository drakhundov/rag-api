"""Smoke tests for the four goals: library import, terminal mode, Chainlit handlers."""

import builtins
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ragsuite.core.types import Answer

SRC_DIR = Path(__file__).resolve().parents[1] / "src"

# utilities.pdf needs PyMuPDF, which isn't installed yet (see TODO: fitz is the wrong package).
LIBRARY_MODULES = sorted(
    ".".join(p.relative_to(SRC_DIR).with_suffix("").parts).removesuffix(".__init__")
    for p in (SRC_DIR / "ragsuite").rglob("*.py")
    if p.name != "pdf.py"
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


class FakeWorkspace:
    def __init__(self, index_dir=None):
        self.index_dir = index_dir
        self.queries = []
        self.added = []

    def ask(self, query):
        self.queries.append(query)
        return Answer(text=f"**answer** to {query}", sources=[])

    def add_files(self, files):
        self.added.append(dict(files))
        return list(dict(files).values())


def test_terminal_mode_answers_until_ctrl_c(monkeypatch, capsys):
    app = importlib.import_module("app")
    inputs = iter(["", "What is RAG?"])

    def fake_input(prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", fake_input)
    workspace = FakeWorkspace()

    app.run_terminal_mode(workspace)

    assert workspace.queries == ["What is RAG?"]
    out = capsys.readouterr().out
    assert "answer" in out and "Exiting" in out


@pytest.fixture
def app_cl(monkeypatch):
    # Chainlit reads .chainlit/config.toml from the working directory on import.
    monkeypatch.chdir(SRC_DIR.parent)
    return importlib.import_module("app_cl")


def test_chainlit_first_upload_opens_the_workspace_then_adds(app_cl, monkeypatch, tmp_path):
    monkeypatch.setattr(app_cl, "Workspace", FakeWorkspace)
    index_dir = str(tmp_path / "idx")

    workspace = app_cl._index_files({"/stored/1.txt": "a.txt"}, None, index_dir)
    assert workspace.index_dir == index_dir
    assert workspace.added == [{"/stored/1.txt": "a.txt"}]

    same = app_cl._index_files({"/stored/2.txt": "b.txt"}, workspace, index_dir)
    assert same is workspace
    assert workspace.added[-1] == {"/stored/2.txt": "b.txt"}
