"""End-to-end tests for the metadata returned by the loader on the example PDFs."""

from __future__ import annotations

from pathlib import Path

import pytest

from langchain_pymupdf4llm import PyMuPDF4LLMLoader

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"

pytestmark = pytest.mark.e2e

_BASE_KEYS = {
    "producer",
    "creator",
    "creationdate",
    "source",
    "file_path",
    "total_pages",
    "format",
    "title",
    "author",
    "subject",
    "keywords",
    "moddate",
    "trapped",
    "modDate",
    "creationDate",
}


def test_page_mode_metadata_keys_and_values() -> None:
    """Page mode returns the exact metadata keys and the values set in metadata.pdf."""
    path = _DOCS_DIR_PATH / "metadata.pdf"

    docs = PyMuPDF4LLMLoader(str(path), mode="page").load()
    metadata = docs[0].metadata

    # The duplicate-looking keys (source/file_path, creationdate/creationDate,
    # moddate/modDate) are kept on purpose to match LangChain's own PyMuPDF loader.
    assert set(metadata) == _BASE_KEYS | {"page"}
    assert metadata["source"] == str(path)
    assert metadata["file_path"] == str(path)
    assert metadata["total_pages"] == 1
    assert metadata["page"] == 0
    assert metadata["title"] == "Metadata Test Title"
    assert metadata["author"] == "Metadata Test Author"
    assert metadata["subject"] == "Metadata Test Subject"
    assert metadata["keywords"] == "alpha, beta, gamma"
    assert metadata["creator"] == "Metadata Test Creator"
    assert metadata["creationdate"] == "2024-01-01T00:00:00+00:00"
    assert metadata["moddate"] == "2024-01-01T00:00:00+00:00"
    assert metadata["creationDate"] == "D:20240101000000Z"
    assert metadata["modDate"] == "D:20240101000000Z"


def test_single_mode_metadata_keys() -> None:
    """Single mode returns the same metadata keys as page mode, without page."""
    path = _DOCS_DIR_PATH / "metadata.pdf"

    docs = PyMuPDF4LLMLoader(str(path), mode="single").load()
    metadata = docs[0].metadata

    # The duplicate-looking keys (source/file_path, creationdate/creationDate,
    # moddate/modDate) are kept on purpose to match LangChain's own PyMuPDF loader.
    assert set(metadata) == _BASE_KEYS
    assert metadata["title"] == "Metadata Test Title"
    assert metadata["total_pages"] == 1


def test_missing_metadata_fields_are_empty_strings() -> None:
    """A PDF with no title, author, subject or keywords gives empty strings."""
    path = _DOCS_DIR_PATH / "long.pdf"

    docs = PyMuPDF4LLMLoader(str(path), mode="page", use_layout=False).load()
    metadata = docs[0].metadata

    assert metadata["title"] == ""
    assert metadata["author"] == ""
    assert metadata["subject"] == ""
    assert metadata["keywords"] == ""
