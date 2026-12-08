"""FileSystemReader behaviour on generated files (test_doc_loader.py covers the sample data/)."""

import pytest

from ragsuite.ingestion import FileSystemReader


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "skip.md").write_text("# not allowed by default", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("c", encoding="utf-8")
    return tmp_path


def test_directory_scan_skips_disallowed_formats_in_sorted_order(tree):
    docs = FileSystemReader().load(dlst=[tree])

    assert [d.page_content for d in docs] == ["a", "b"]


def test_recursive_directory_scan(tree):
    docs = FileSystemReader().load(dlst=[tree], recursive=True)

    assert [d.page_content for d in docs] == ["a", "b", "c"]


def test_load_does_not_modify_the_callers_list(tree):
    flst = [tree / "a.txt"]

    FileSystemReader().load(flst, dlst=[tree])

    assert flst == [tree / "a.txt"]


def test_explicit_file_with_disallowed_format_raises(tree):
    with pytest.raises(ValueError, match="is not allowed"):
        FileSystemReader().load([tree / "skip.md"])
