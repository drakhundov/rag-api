"""Deals with loading documents from the file system."""

import logging
import os
from pathlib import Path
from collections import deque
from typing import List

import pymupdf
from langchain_core.documents import Document

from ragsuite.ingestion.document_formats import DocumentFormat, DocumentFormatError, FORMAT_CHECKERS
from ragsuite.utilities import err

logger: logging.Logger = logging.getLogger(__name__)

# Kept as an alias so callers/tests can `from ragsuite.ingestion import DocFmt`
# without caring that the enum itself lives in document_formats.
DocFmt = DocumentFormat

ALL_AVAILABLE_FMTS = [DocFmt.TXT.value, DocFmt.PDF.value]


class FileSystemReader:
    def __init__(self, allowed_fmts: List = ALL_AVAILABLE_FMTS, check_format: bool = False):
        """
        Args:
            allowed_fmts:
                which formats (DocFmt members or their string values, e.g. ".txt") this
                loader will accept. Defaults to txt and pdf.
            check_format:
                if True, every loaded document is run through its format's checker
                (see `ragsuite.ingestion.document_formats`) before being returned, and
                DocumentFormatError is raised on anything corrupted or malformed.
                If False (default), documents are ingested as-is without verification.
        """
        self.allowed_fmts = [self._normalize_fmt(fmt) for fmt in allowed_fmts]
        self.check_format = check_format

    @staticmethod
    def _normalize_fmt(fmt) -> str:
        if isinstance(fmt, DocFmt):
            return fmt.value
        return str(fmt)

    def load(self, flst: List[Path] | List[str] = None, dlst: List[Path] | List[str] = None, recursive: bool = False) -> List[Document]:
        """
            Args:
                flst:
                    list of file paths to load into documents.
                dlst:
                    list of directories to scrap for for files confomring to allowed_fmts.
                recursive:
                    if true, dlst will be searched recursively.
            Returns:
                list of LangChain Document objects.
            """
        if flst is None and dlst is None:
            err.log_and_raise(
                logger,
                ValueError("Must provide a list of file paths or directories to parse"),
            )
        # A copy: files found in dlst are added to it, and the caller's list must stay as it was.
        flst = list(flst or [])
        dlst = list(dlst or [])
        # First, add files from dlst to the list, next parse all files.
        # Directory entries are sorted and visited breadth-first, so the order is reproducible.
        q = deque()
        q.extend([os.path.join(dpath, child) for dpath in dlst for child in sorted(os.listdir(dpath))])
        while q:
            p = q.popleft()
            if os.path.isdir(p) and recursive:
                q.extend([os.path.join(p, child) for child in sorted(os.listdir(p))])
            elif os.path.isfile(p) and Path(p).suffix.lower() in self.allowed_fmts:
                # Files in a scanned directory are filtered by format; only files the caller
                # names explicitly raise when their format isn't allowed.
                flst.append(p)
        docs = []
        for fpath in flst:
            if not os.path.exists(fpath):
                err.log_and_raise(
                    logger,
                    FileNotFoundError(
                        f"Can't load document: couldn't locate path {fpath}"
                    ),
                )
            docs.extend(self._load_doc_from_fs(Path(fpath)))
        return docs

    @staticmethod
    def _load_pdf(fpath: Path) -> List[Document]:
        """
        One Document per page, with "page" (0-based index), "page_label" (the printed label,
        e.g. "iii"; the page number when the PDF defines none) and "total_pages".

        PyMuPDF parses in C and groups glyphs into words. pypdf (PyPDFLoader) tokenizes the page
        content in pure Python and guesses spaces from glyph positions: on PDFs that draw text
        glyph by glyph it was ~19x slower (anayasa.pdf: 28 s vs 1.5 s) and produced "K a n u n".
        """
        try:
            pdf = pymupdf.open(fpath)
        except pymupdf.FileDataError as e:
            err.log_and_raise(logger, DocumentFormatError(f"{fpath}: not a readable PDF ({e})"))
        with pdf:
            if pdf.needs_pass:
                err.log_and_raise(logger, DocumentFormatError(f"{fpath}: PDF is encrypted"))
            return [
                Document(
                    page_content=page.get_text(),
                    metadata={
                        "page": i,
                        "page_label": page.get_label() or str(i + 1),
                        "total_pages": pdf.page_count,
                    },
                )
                for i, page in enumerate(pdf)
            ]

    def _load_doc_from_fs(self, fpath: Path) -> List[Document]:
        if not os.path.exists(fpath):
            err.log_and_raise(
                logger,
                FileNotFoundError(f"Can't load document: couldn't locate path {fpath}")
            )

        suffix = fpath.suffix.lower()
        if suffix not in self.allowed_fmts:
            err.log_and_raise(
                logger,
                ValueError(f"FSReader: format {suffix} is not allowed in this object")
            )

        logger.debug(f"Loading document from {fpath}")
        if suffix == DocFmt.PDF.value:
            docs = self._load_pdf(fpath)
        elif suffix in {DocFmt.TXT.value, DocFmt.MD.value, DocFmt.HTML.value}:
            # Each file becomes exactly one Document.
            docs = [Document(page_content=fpath.read_text(encoding="utf-8"))]
        else:
            err.log_and_raise(
                logger,
                ValueError(
                    f"Unsupported file type: {fpath.suffix}. Only {','.join(self.allowed_fmts)} formats are supported and allowed"
                ),
            )

        if self.check_format:
            checker = FORMAT_CHECKERS.get(DocFmt(suffix))
            if checker is not None:
                checker.check(fpath, docs)
            else:
                err.log_and_raise(
                    logger,
                    ModuleNotFoundError(f"Could not locate checker for {suffix} format")
                )

        for doc in docs:
            doc.metadata["source"] = str(fpath)
        return docs
