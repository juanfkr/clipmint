from pathlib import Path

import pytest

from clipmint import worker
from clipmint.errors import PipelineError
from clipmint.models import ClipEdit, Stage, State
from clipmint.pipeline import ingest
from clipmint.storage import VideoFolder, VideoStore


@pytest.fixture
def store(tmp_path: Path) -> VideoStore:
    return VideoStore(tmp_path / "data")


@pytest.fixture
def folder(store: VideoStore) -> VideoFolder:
    folder = store.new_folder("Video")
    store.enqueue(folder, "Video")
    return folder


def set_state(folder: VideoFolder, state: State) -> None:
    status = folder.read_status()
    status.state = state
    folder.write_status(status)


def fail_with(error: Exception) -> object:
    def process(*_: object) -> None:
        raise error

    return process


def test_successful_video_is_done(
    store: VideoStore, folder: VideoFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker.runner, "process", lambda _, report: report(Stage.RENDER, 1.0))

    assert worker.run_once(store)
    assert not worker.run_once(store)

    status = folder.read_status()
    assert (status.state, status.stage, status.progress) == (State.DONE, Stage.RENDER, 1.0)


@pytest.mark.parametrize(
    ("error", "message"),
    [(PipelineError("Sem áudio"), "Sem áudio"), (ValueError("secret"), "Erro inesperado")],
)
def test_failure_is_recorded_and_can_be_retried(
    store: VideoStore,
    folder: VideoFolder,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    message: str,
) -> None:
    monkeypatch.setattr(worker.runner, "process", fail_with(error))
    worker.run_once(store)

    status = folder.read_status()
    assert status.state is State.FAILED
    assert status.error is not None and status.error.startswith(message)

    monkeypatch.setattr(worker.runner, "process", lambda *_: None)
    folder.request_retry()
    worker.run_once(store)

    status = folder.read_status()
    assert (status.state, status.error) == (State.DONE, None)


def test_interrupted_video_returns_to_the_queue(store: VideoStore, folder: VideoFolder) -> None:
    set_state(folder, State.RUNNING)

    worker.recover_interrupted(store)

    assert folder.read_status().state is State.QUEUED


def test_edit_is_applied_once(
    store: VideoStore, folder: VideoFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    applied: list[tuple[int, ClipEdit]] = []
    monkeypatch.setattr(
        worker.runner, "edit_clip", lambda _, index, edit: applied.append((index, edit))
    )
    edit = ClipEdit(start=1, end=40)
    set_state(folder, State.DONE)
    folder.request_edit(2, edit)

    worker.run_once(store)
    worker.run_once(store)

    assert applied == [(2, edit)]


def test_link_reaches_the_data_directory_only_after_the_download(
    store: VideoStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = store.new_import()
    store.enqueue(folder, "https://example.com/v", source_url="https://example.com/v")
    monkeypatch.setattr(ingest, "download", fail_with(PipelineError("pediu login")))
    worker.run_once(store)

    assert list(store.root.iterdir()) == []
    assert store.get(folder.id).read_status().error == "pediu login"

    def download(_url: str, path: Path, _progress: object) -> str:
        (path / "source.mp4").write_bytes(b"video")
        return "Meu vídeo"

    monkeypatch.setattr(ingest, "download", download)
    monkeypatch.setattr(ingest, "check_source", fail_with(PipelineError("curto")))
    folder.request_retry()
    worker.run_once(store)

    [published] = store.folders()
    assert published.path.parent == store.root
    assert published.path.name.endswith("_Meu_vídeo")
    assert published.source_path is not None
    assert published.read_status().error == "curto"
