"""Unit tests for the PyMuPDF4LLM loader internals."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from langchain_pymupdf4llm import pymupdf4llm_loader as loader_module
from langchain_pymupdf4llm.pymupdf4llm_loader import PyMuPDF4LLMLoader

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize(
    "path",
    ["not-a-real-file.pdf", r"C:\missing.pdf", "C://Users//me//missing.pdf"],
)
def test_base_loader_rejects_invalid_file_path(path: str) -> None:
    """Test invalid paths raise a clear ValueError."""
    with pytest.raises(
        ValueError,
        match="is not a valid file or URL",
    ):
        PyMuPDF4LLMLoader(file_path=path)


def test_loader_runtime_kwargs_emit_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Test runtime kwargs passed to load produce a warning and are ignored."""
    file_path = _DOCS_DIR_PATH / "text.pdf"
    loader = PyMuPDF4LLMLoader(file_path=file_path, use_layout=False)

    docs = loader.load(headers="SECRET")

    assert len(docs) == 1
    assert "Runtime arguments passed to `load` are ignored" in caplog.text
    assert "headers" in caplog.text
    assert "SECRET" not in caplog.text


def test_loader_rejects_s3_url_with_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test s3:// URLs fail fast with guidance instead of a missing-file error."""
    get = Mock()
    monkeypatch.setattr(loader_module.requests, "get", get)

    with pytest.raises(
        ValueError,
        match=(
            r"s3:// URL s3://bucket/key\.pdf is not supported; "
            r"pass a presigned https URL"
        ),
    ):
        PyMuPDF4LLMLoader(file_path="s3://bucket/key.pdf")

    get.assert_not_called()


def test_home_directory_is_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test ~ in a path means the user's home folder."""
    monkeypatch.setenv("HOME", str(_DOCS_DIR_PATH))

    assert PyMuPDF4LLMLoader("~/text.pdf").source == str(_DOCS_DIR_PATH / "text.pdf")
