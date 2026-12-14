from ragsuite.core.types import Answer, QueryStr
from ragsuite.service import Workspace


def write(tmp_path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_added_files_cite_the_given_names(tmp_path):
    stored = write(tmp_path, "3f2b-uuid.txt", "uploaded text")
    workspace = Workspace(tmp_path / "idx")

    assert workspace.add_files({stored: "notes.txt"}) == ["notes.txt"]

    [chunk] = workspace.search(QueryStr("uploaded"), top_k=1)
    assert chunk.metadata["source"] == "notes.txt"


def test_a_list_of_paths_cites_the_paths(tmp_path):
    path = write(tmp_path, "a.txt", "some text")
    workspace = Workspace(tmp_path / "idx")

    assert workspace.add_files([path]) == [path]
    assert workspace.search(QueryStr("text"), top_k=1)[0].metadata["source"] == path


def test_search_ranks_the_matching_document_first(tmp_path):
    workspace = Workspace(tmp_path / "idx")
    workspace.add_files({
        write(tmp_path, "1.txt", "apples apples apples"): "fruit.txt",
        write(tmp_path, "2.txt", "zzz qqq xxx"): "noise.txt",
    })

    results = workspace.search(QueryStr("apples"), top_k=2)

    assert [doc.metadata["source"] for doc in results][0] == "fruit.txt"


def test_workspaces_keep_their_documents_apart(tmp_path):
    first, second = Workspace(tmp_path / "one"), Workspace(tmp_path / "two")
    first.add_files({write(tmp_path, "a.txt", "only in the first"): "a.txt"})

    assert second.search(QueryStr("first"), top_k=4) == []


def test_ask_returns_the_engine_answer(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path / "idx")
    expected = Answer(text="42", sources=[])
    monkeypatch.setattr(workspace.engine, "answer", lambda query: expected)

    assert workspace.ask(QueryStr("meaning?")) is expected
