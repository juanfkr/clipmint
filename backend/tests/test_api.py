from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clipmint.main import app, get_store
from clipmint.models import Clip, ClipEdit, Layout, Sentence, State, Transcript
from clipmint.storage import VideoFolder, VideoStore


@pytest.fixture
def store(tmp_path: Path) -> VideoStore:
    return VideoStore(tmp_path / "data")


@pytest.fixture
def client(store: VideoStore) -> Iterator[TestClient]:
    app.dependency_overrides[get_store] = lambda: store
    # Without a "with" block the lifespan does not run, so no worker is started.
    yield TestClient(app, base_url="http://localhost")
    app.dependency_overrides.clear()


@pytest.fixture
def finished(store: VideoStore) -> VideoFolder:
    folder = store.new_folder("Video")
    store.enqueue(folder, "Pronto")
    status = folder.read_status()
    status.state = State.DONE
    folder.write_status(status)
    clip = Clip(index=1, start=0, end=30, title="O quê? É/isso", score=9, layout="fit")
    folder.write_clips([clip])
    folder.clips_dir.mkdir()
    folder.clip_path(1).write_bytes(b"0123456789")
    return folder


def test_upload_is_stored_and_queued(client: TestClient, store: VideoStore) -> None:
    response = client.put(
        "/api/videos/upload",
        params={"filename": "../../Minha aula.MP4", "terms": " evals "},
        content=b"video",
    )

    assert response.status_code == 201
    folder = store.get(response.json()["status"]["id"])
    assert folder.source_path == folder.path / "source.mp4"
    assert folder.source_path.read_bytes() == b"video"
    assert folder.read_status().title == "Minha aula"
    assert folder.read_status().terms == "evals"
    assert client.get("/api/videos").json()[0]["status"]["state"] == "queued"


def test_url_is_queued_and_bad_url_is_rejected(client: TestClient) -> None:
    good = client.post("/api/videos", json={"url": " https://example.com/v "})
    bad = client.post("/api/videos", json={"url": "file:///etc/passwd"})

    assert good.json()["status"]["source_url"] == "https://example.com/v"
    assert bad.status_code == 422
    assert len(client.get("/api/videos").json()) == 1


def test_clip_can_be_played_and_downloaded(client: TestClient, finished: VideoFolder) -> None:
    url = f"/api/videos/{finished.id}/clips/1/file"

    partial = client.get(url, headers={"Range": "bytes=2-4"})
    download = client.get(url, params={"download": True})

    assert (partial.status_code, partial.content) == (206, b"234")
    assert download.headers["content-disposition"].startswith("attachment")
    assert client.get(url.replace("clips/1", "clips/2")).status_code == 404


def test_edit_is_left_for_the_worker(client: TestClient, finished: VideoFolder) -> None:
    url = f"/api/videos/{finished.id}/clips/1"
    edit = {"start": 5, "end": 45.5, "layout": "face", "cut_pauses": False}

    assert client.put(url, json=edit).status_code == 202
    assert client.put(url.replace("clips/1", "clips/2"), json=edit).status_code == 404

    expected = ClipEdit(start=5, end=45.5, layout=Layout.FACE, cut_pauses=False)
    assert finished.edit_requests() == {1: expected}
    assert client.get("/api/videos").json()[0]["pending_edits"] == {"1": edit}


@pytest.mark.parametrize(
    "change",
    [{"end": 5}, {"end": 1}, {"end": 500}, {"start": -1}, {"layout": "mixed"}, {"layout": "other"}],
)
def test_invalid_edits_are_rejected(
    client: TestClient, finished: VideoFolder, change: dict[str, object]
) -> None:
    edit = {"start": 5, "end": 45, "layout": None, "cut_pauses": True} | change

    assert client.put(f"/api/videos/{finished.id}/clips/1", json=edit).status_code == 422


def test_sentences_are_listed_after_the_transcription(
    client: TestClient, finished: VideoFolder
) -> None:
    url = f"/api/videos/{finished.id}/sentences"
    assert client.get(url).status_code == 404

    sentence = Sentence(start=0, end=2, text="Olá.")
    finished.write_transcript(Transcript(language="pt", sentences=[sentence], words=[]))

    assert client.get(url).json() == [{"start": 0, "end": 2, "text": "Olá."}]


def test_only_failed_videos_can_be_retried(client: TestClient, finished: VideoFolder) -> None:
    url = f"/api/videos/{finished.id}/retry"
    assert client.post(url).status_code == 409

    status = finished.read_status()
    status.state = State.FAILED
    finished.write_status(status)

    assert client.post(url).status_code == 202
    assert finished.take_retry_request()


def test_unknown_video_and_foreign_host_are_refused(client: TestClient) -> None:
    assert client.post("/api/videos/000000000000/retry").status_code == 404
    assert client.get("/api/videos", headers={"Host": "evil.example"}).status_code == 400
