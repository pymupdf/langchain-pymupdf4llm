"""Regression tests for S3-compatible presigned URLs (issue #17), using MinIO."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import boto3
import pytest
import requests
from botocore.client import BaseClient
from botocore.config import Config

from langchain_pymupdf4llm import PyMuPDF4LLMLoader

# Chainguard's free build; the official minio/minio image is gone from Docker Hub.
_IMAGE = (
    "cgr.dev/chainguard/minio"
    "@sha256:7cba7a29c46ea160cf4680fec4071732fb46837c2ef403bd322cd8ed8a7c2589"
)
_PDF_PATH = Path(__file__).parents[1] / "examples" / "text.pdf"
_BUCKET = "docs"
_KEY = "text.pdf"
_USER = "minioadmin"
_PASSWORD = "minioadmin"  # noqa: S105

pytestmark = [pytest.mark.docker, pytest.mark.enable_socket]


def _docker(*args: str) -> str:
    """Run a docker command and return its stripped stdout."""
    result = subprocess.run(  # noqa: S603
        ["docker", *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _require_docker() -> None:
    """Skip when Docker is unusable, but fail instead of skipping in CI."""
    problem = ""
    if shutil.which("docker") is None:
        problem = "docker not found on PATH"
    else:
        try:
            _docker("info")
        except subprocess.CalledProcessError as exc:
            problem = f"`docker info` failed: {exc.stderr.strip()}"
    if not problem:
        return
    if os.environ.get("CI"):
        pytest.fail(f"Docker is required in CI: {problem}")
    pytest.skip(f"Docker is not usable: {problem}")


def _wait_until_ready(endpoint: str, timeout: float = 60) -> None:
    """Poll MinIO's health endpoint until it is ready or the timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{endpoint}/minio/health/ready", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    pytest.fail(f"MinIO was not ready within {timeout:.0f} seconds")


@pytest.fixture(scope="module")
def s3_client() -> Iterator[BaseClient]:
    """Start MinIO, create the bucket, upload the PDF, and always clean up."""
    _require_docker()
    container = _docker(
        "run",
        "--rm",
        "-d",
        "-p",
        "127.0.0.1::9000",
        "-e",
        f"MINIO_ROOT_USER={_USER}",
        "-e",
        f"MINIO_ROOT_PASSWORD={_PASSWORD}",
        _IMAGE,
        "server",
        "/tmp/data",  # noqa: S108
    )
    try:
        mapping = _docker("port", container, "9000/tcp").splitlines()[0]
        endpoint = f"http://127.0.0.1:{mapping.rsplit(':', 1)[1]}"
        _wait_until_ready(endpoint)
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=_USER,
            aws_secret_access_key=_PASSWORD,
            region_name="us-east-1",
            config=Config(signature_version="s3v4"),
        )
        client.create_bucket(Bucket=_BUCKET)
        client.upload_file(str(_PDF_PATH), _BUCKET, _KEY)
        yield client
    finally:
        subprocess.run(  # noqa: S603
            ["docker", "rm", "-f", container],  # noqa: S607
            check=False,
            capture_output=True,
        )


def _presign(client: BaseClient, expires_in: int) -> str:
    """Return a presigned GET URL for the uploaded PDF."""
    return str(
        client.generate_presigned_url(
            "get_object",
            Params={"Bucket": _BUCKET, "Key": _KEY},
            ExpiresIn=expires_in,
        )
    )


def test_minio_presigned_url_loads(s3_client: BaseClient) -> None:
    """A valid MinIO presigned URL loads as a single document."""
    url = _presign(s3_client, expires_in=600)

    docs = PyMuPDF4LLMLoader(url, use_layout=False).load()

    assert len(docs) == 1
    assert docs[0].metadata["source"] == url.partition("?")[0]
    assert "extraordinarily" in docs[0].page_content


def test_minio_expired_presigned_url_raises(s3_client: BaseClient) -> None:
    """An expired MinIO presigned URL raises a ValueError mentioning 403."""
    url = _presign(s3_client, expires_in=1)
    time.sleep(2)

    with pytest.raises(ValueError, match="403"):
        PyMuPDF4LLMLoader(url, use_layout=False).load()
