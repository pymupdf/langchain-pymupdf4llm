"""Integration tests for HTTP loading in PyMuPDF4LLMLoader."""

from __future__ import annotations

import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_pymupdf4llm import pymupdf4llm_loader as loader_module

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


def test_loader_http_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test loading a PDF from an HTTP URL without opening a socket."""
    file_path = "https://example.test/sample_1.pdf"
    headers = {"Authorization": "Bearer test-token"}
    calls: list[_RequestCall] = []

    def fake_get(
        url: str,
        *,
        headers: Mapping[str, str] | None,
        timeout: int,
    ) -> _FakeResponse:
        calls.append(_RequestCall(url=url, headers=headers, timeout=timeout))
        return _FakeResponse(
            status_code=requests.codes.ok,
            content=(_DOCS_DIR_PATH / "text.pdf").read_bytes(),
        )

    monkeypatch.setattr(requests, "get", fake_get)

    loader = PyMuPDF4LLMLoader(
        file_path=file_path,
        use_layout=False,
        headers=headers,
    )

    docs = list(loader.lazy_load())

    assert len(docs) == 1
    assert "extraordinarily" in docs[0].page_content
    assert docs[0].metadata["source"] == file_path
    assert calls == [
        _RequestCall(
            url=file_path,
            headers=headers,
            timeout=loader_module._REQUEST_TIMEOUT_SECONDS,
        ),
    ]


@pytest.mark.parametrize(
    ("url", "expected_source"),
    [
        pytest.param(
            "https://bucket.s3.amazonaws.com/text.pdf?versionId=v1"
            "&X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIA123"
            "&X-Amz-Security-Token=secret&X-Amz-Signature=secret",
            "https://bucket.s3.amazonaws.com/text.pdf?versionId=v1",
            id="s3-v4",
        ),
        pytest.param(
            "https://bucket.s3.amazonaws.com/text.pdf"
            "?AWSAccessKeyId=AKIA123&Signature=secret",
            "https://bucket.s3.amazonaws.com/text.pdf",
            id="s3-v2",
        ),
        pytest.param(
            "https://storage.googleapis.com/bucket/text.pdf"
            "?X-Goog-Credential=account&X-Goog-Signature=secret",
            "https://storage.googleapis.com/bucket/text.pdf",
            id="gcs",
        ),
        pytest.param(
            "https://account.blob.core.windows.net/docs/text.pdf?sig=secret%3D",
            "https://account.blob.core.windows.net/docs/text.pdf",
            id="azure",
        ),
        pytest.param(
            "https://example.test/text.pdf"
            "?id=42&token=secret&name=a%20b&auth_token=secret&empty=#page=1",
            "https://example.test/text.pdf?id=42&name=a%20b&empty=#page=1",
            id="tokens-between-other-parameters",
        ),
        pytest.param(
            "https://user:secret@example.test:8443/text.pdf?id=42",
            "https://example.test:8443/text.pdf?id=42",
            id="user-and-password",
        ),
        pytest.param(
            "https://example.test/text.pdf?x-oss-credential=secret&jwt=secret"
            "&GoogleAccessId=secret&Key-Pair-Id=secret&api_key=secret"
            "&X%2DAmz%2DSignature=secret&id=42",
            "https://example.test/text.pdf?id=42",
            id="other-providers",
        ),
    ],
)
def test_url_credentials_are_not_in_metadata(
    url: str,
    expected_source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test URL credentials are used for the download but kept out of metadata."""
    response = _FakeResponse(
        status_code=requests.codes.ok,
        content=(_DOCS_DIR_PATH / "text.pdf").read_bytes(),
    )
    fake_get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", fake_get)

    metadata = PyMuPDF4LLMLoader(url, use_layout=False).load()[0].metadata

    assert fake_get.call_args.args == (url,)
    assert metadata["source"] == expected_source
    assert metadata["file_path"] == expected_source


@pytest.mark.parametrize(
    "url",
    [
        "s3://bucket/sample.pdf?X-Amz-Signature=SECRET",
        "http:/example.test/sample.pdf?X-Amz-Signature=SECRET",
        "http:/user:SECRET@example.test/sample.pdf",
        "https://user:SECRET@example\u2100.test/sample.pdf",
    ],
    ids=["s3", "mistyped-url", "mistyped-url-user-info", "invalid-host"],
)
def test_url_credentials_are_not_in_validation_errors(url: str) -> None:
    """Verify rejected URLs are reported without their credentials."""
    with pytest.raises(ValueError, match=r"sample\.pdf") as error:
        PyMuPDF4LLMLoader(url)

    assert "SECRET" not in str(error.value)


def test_url_credentials_are_not_in_download_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failed downloads keep their error type but not the credentials."""
    # Longer than a file path can be, so it must not be checked as a file.
    url = f"https://example.test/sample.pdf?X-Amz-Signature={'SECRET' * 1000}"
    failure = requests.ConnectionError(f"Max retries exceeded with url: {url}")
    monkeypatch.setattr(loader_module.requests, "get", Mock(side_effect=failure))

    with pytest.raises(requests.ConnectionError, match=r"sample\.pdf") as error:
        PyMuPDF4LLMLoader(url)

    assert "SECRET" not in "".join(traceback.format_exception(error.value))
