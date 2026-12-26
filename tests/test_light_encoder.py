import hashlib
from pathlib import Path

import httpx
import pytest

from openassistant.light import encoder
from openassistant.light.encoder import (
    download_light_model,
    light_model_files,
    light_model_is_ready,
)

CONTENT = {"model.onnx": b"model", "vocab.txt": b"vocabulary"}


@pytest.fixture
def digests(monkeypatch: pytest.MonkeyPatch) -> None:
    files = {name: (name, hashlib.sha256(data).hexdigest()) for name, data in CONTENT.items()}
    monkeypatch.setattr(encoder, "_FILES", files)


def serve(content: dict[str, bytes]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        return (
            httpx.Response(200, content=content[name]) if name in content else httpx.Response(404)
        )

    return httpx.MockTransport(handler)


@pytest.mark.usefixtures("digests")
def test_download_replaces_a_damaged_model_and_happens_once(tmp_path: Path) -> None:
    directory = tmp_path / "data" / "light"
    directory.mkdir(parents=True)
    (directory / "model.onnx").write_bytes(b"mod")
    assert not light_model_is_ready(directory)

    download_light_model(directory, serve(CONTENT))
    download_light_model(directory, serve({}))

    assert light_model_is_ready(directory)
    assert sorted(directory.iterdir()) == sorted(light_model_files(directory))


@pytest.mark.usefixtures("digests")
@pytest.mark.parametrize("content", [{}, {**CONTENT, "model.onnx": b"<html>"}])
def test_failed_download_leaves_nothing_behind(tmp_path: Path, content: dict[str, bytes]) -> None:
    with pytest.raises(OSError, match="^The download of the light model failed"):
        download_light_model(tmp_path, serve(content))
    assert list(tmp_path.iterdir()) == []
