"""FileSystemReader behaviour on generated files (test_doc_loader.py covers the sample data/)."""

import pytest

from ragsuite.ingestion import DocumentFormatError, FileSystemReader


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


def make_pdf(path, pages, labels=False, password=None):
    import pymupdf

    pdf = pymupdf.open()
    for text in pages:
        pdf.new_page().insert_text((72, 72), text)
    if labels:
        pdf.set_page_labels([{"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1}])
    options = {}
    if password:
        options = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": password, "owner_pw": password}
    pdf.save(path, **options)
    return path


def test_pdf_pages_become_documents_with_page_metadata(tmp_path):
    path = make_pdf(tmp_path / "doc.pdf", ["First page text.", "Second page text."])

    docs = FileSystemReader().load([path])

    assert [d.page_content.strip() for d in docs] == ["First page text.", "Second page text."]
    assert [d.metadata["page"] for d in docs] == [0, 1]
    # Without page labels in the PDF, the label is the page number.
    assert [d.metadata["page_label"] for d in docs] == ["1", "2"]
    assert all(d.metadata["total_pages"] == 2 and d.metadata["source"] == str(path) for d in docs)


def test_pdf_page_labels_are_kept(tmp_path):
    path = make_pdf(tmp_path / "front.pdf", ["a", "b", "c"], labels=True)

    assert [d.metadata["page_label"] for d in FileSystemReader().load([path])] == ["i", "ii", "iii"]


def test_corrupted_and_encrypted_pdfs_are_format_errors(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7 this is not really a pdf")
    locked = make_pdf(tmp_path / "locked.pdf", ["secret"], password="pw")

    for path in (broken, locked):
        with pytest.raises(DocumentFormatError):
            FileSystemReader().load([path])
