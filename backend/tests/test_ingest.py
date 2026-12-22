from pathlib import Path

import pytest

from clipmint.errors import PipelineError
from clipmint.pipeline.ingest import download, is_supported_url


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "ftp://example.com/a.mp4", "example.com", "https://", "http://["]
)
def test_unsupported_urls_are_rejected(url: str, tmp_path: Path) -> None:
    assert not is_supported_url(url)
    with pytest.raises(PipelineError):
        download(url, tmp_path, lambda _: None)


def test_web_urls_are_supported() -> None:
    assert is_supported_url("https://example.com/watch?v=1")
