"""Integration tests for the PyMuPDF4LLM loader."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
import requests
from langchain_core.document_loaders import BaseBlobParser, Blob
from langchain_core.documents import Document

from langchain_pymupdf4llm import PyMuPDF4LLMLoader

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"

pytestmark = pytest.mark.integration


@dataclass(frozen=True)
class _RequestCall:
    """Captured request arguments for mocked HTTP loader tests."""

    url: str
    headers: Mapping[str, str] | None
    timeout: int


@dataclass(frozen=True)
class _FakeResponse:
    """Minimal response shape used by BasePDFLoader."""

    status_code: int
    content: bytes


class _DummyImageParser(BaseBlobParser):
    """Small parser used to assert loader image parser forwarding."""

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        """Return deterministic image content."""
        del blob
        yield Document(page_content="image text")


def test_pymupdf4llm_loader_http_status_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test non-200 HTTP responses raise a clear ValueError."""
    file_path = "https://example.test/missing.pdf"

    def fake_get(
        url: str,
        *,
        headers: Mapping[str, str] | None,
        timeout: int,
    ) -> _FakeResponse:
        del url, headers, timeout
        return _FakeResponse(status_code=404, content=b"")

    monkeypatch.setattr(requests, "get", fake_get)

    with pytest.raises(
        ValueError,
        match="Check the URL of your file; returned status code 404",
    ):
        PyMuPDF4LLMLoader(file_path=file_path)


def test_loader_uses_layout_by_default() -> None:
    """Test the loader turns layout mode on by default."""
    file_path = _DOCS_DIR_PATH / "sample_1.pdf"

    loader = PyMuPDF4LLMLoader(file_path=file_path)

    assert loader.parser.use_layout is True


def test_loader_forwards_parser_options() -> None:
    """Test loader forwards public parser options during initialization."""
    file_path = _DOCS_DIR_PATH / "sample_1.pdf"
    image_parser = _DummyImageParser()
    auth_value = "test-password"

    loader = PyMuPDF4LLMLoader(
        file_path=file_path,
        password=auth_value,
        mode="single",
        pages_delimiter="<<<PAGE>>>",
        extract_images=True,
        images_parser=image_parser,
        use_layout=False,
        table_strategy="lines",
    )

    assert loader.parser.password == auth_value
    assert loader.parser.mode == "single"
    assert loader.parser.pages_delimiter == "<<<PAGE>>>"
    assert loader.parser.extract_images is True
    assert loader.parser.images_parser is image_parser
    assert loader.parser.use_layout is False
    assert loader.parser.pymupdf4llm_kwargs == {"table_strategy": "lines"}
