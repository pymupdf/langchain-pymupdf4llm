"""End-to-end tests that loader options give consistent results on real PDFs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from langchain_core.document_loaders import Blob

from langchain_pymupdf4llm import PyMuPDF4LLMParser

pytestmark = pytest.mark.e2e

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"
_TABLES_PDF = _DOCS_DIR_PATH / "tables.pdf"


def _page_texts(blob: Blob, **kwargs: object) -> list[str]:
    """Parse a blob in page mode and return the text of each page."""
    parser = PyMuPDF4LLMParser(mode="page", **kwargs)  # type: ignore[arg-type]
    return [doc.page_content for doc in parser.lazy_parse(blob)]


def test_path_and_bytes_blobs_give_same_text() -> None:
    """A blob from a file path and a blob from bytes give the same page texts."""
    from_path = _page_texts(Blob.from_path(_TABLES_PDF))
    from_data = _page_texts(Blob.from_data(_TABLES_PDF.read_bytes()))

    assert len(from_path) == 2
    assert from_data == from_path


def test_single_mode_joins_page_texts_with_delimiter() -> None:
    """Single mode equals the page texts joined with the custom delimiter."""
    blob = Blob.from_path(_TABLES_PDF)
    delimiter = "\n<<<PAGE>>>\n"

    pages = _page_texts(blob)
    single = list(
        PyMuPDF4LLMParser(mode="single", pages_delimiter=delimiter).lazy_parse(blob)
    )

    assert len(single) == 1
    assert single[0].page_content == delimiter.join(pages)


def test_use_layout_false_gives_text_for_every_page() -> None:
    """Without layout mode, every page still has non-empty text."""
    pages = _page_texts(Blob.from_path(_TABLES_PDF), use_layout=False)

    assert len(pages) == 2
    assert all(page.strip() for page in pages)


def test_parsing_from_threads_matches_single_parse() -> None:
    """Parsing the same PDF from four threads gives the same page texts."""
    expected = _page_texts(Blob.from_path(_TABLES_PDF))

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_page_texts, Blob.from_path(_TABLES_PDF)) for _ in range(4)
        ]
        results = [future.result() for future in futures]

    assert all(result == expected for result in results)
