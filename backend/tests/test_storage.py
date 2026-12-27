from datetime import datetime
from pathlib import Path

import pytest

from clipmint.models import Clip, Layout, Method, State
from clipmint.storage import VideoNotFoundError, VideoStore, _reserve_folder, write_atomic


@pytest.fixture
def store(tmp_path: Path) -> VideoStore:
    return VideoStore(tmp_path / "data")


def test_failed_write_keeps_previous_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "status.json"
    write_atomic(path, b"old")

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.fsync", fail)
    with pytest.raises(OSError, match="disk full"):
        write_atomic(path, b"new")

    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def test_queue_returns_oldest_queued_video(store: VideoStore) -> None:
    folders = [store.new_folder("Video") for _ in range(3)]
    for number, folder in enumerate(folders):
        store.enqueue(folder, f"Video {number}")
    first = folders[0].read_status()
    first.state = State.DONE
    folders[0].write_status(first)

    queued = store.next_queued()

    assert queued is not None
    assert queued.id == folders[1].id


def test_folder_without_status_is_invisible(store: VideoStore) -> None:
    folder = store.new_folder("Video")

    assert store.folders() == []
    with pytest.raises(VideoNotFoundError):
        store.get(folder.path.name)


@pytest.mark.parametrize("video_id", ["../secret", "", ".", "ABCDEF123456", "0" * 12])
def test_get_rejects_unknown_ids(store: VideoStore, video_id: str) -> None:
    with pytest.raises(VideoNotFoundError):
        store.get(video_id)


def test_clips_round_trip(store: VideoStore) -> None:
    folder = store.new_folder("Video")
    clip = Clip(index=1, start=0, end=42, title="Olá", score=80, method=Method.SPEECH)

    assert folder.read_clips() == []
    folder.write_clips([clip])

    assert folder.read_clips() == [clip]


def test_newer_layout_request_survives_clearing_an_older_one(store: VideoStore) -> None:
    folder = store.new_folder("Video")
    folder.request_layout(1, Layout.FACE)
    folder.request_layout(1, Layout.FIT)

    folder.clear_layout_request(1, handled=Layout.FACE)
    assert folder.layout_requests() == {1: Layout.FIT}

    folder.clear_layout_request(1, handled=Layout.FIT)
    assert folder.layout_requests() == {}


def test_retry_request_is_consumed_once(store: VideoStore) -> None:
    folder = store.new_folder("Video")
    folder.request_retry()

    assert folder.take_retry_request()
    assert not folder.take_retry_request()


@pytest.mark.parametrize(
    ("title", "name"),
    [
        ("O teste do picolé: parte 1/2?", "O_teste_do_picolé_parte_1_2"),
        ("../../etc", "etc"),
        ("...", "Vídeo"),
        ("あ" * 200, "あ" * 55),
        ("palavra " * 20, "_".join(["palavra"] * 7)),
        ("YTSave.to_YouTube_Media_i8-h4AqwC9k_O-teste-do-picolé_002_1080p", "O_teste_do_picolé"),
    ],
)
def test_folder_is_named_after_date_and_title(store: VideoStore, title: str, name: str) -> None:
    created_at = datetime(2026, 12, 22, 13, 41).astimezone()

    first = _reserve_folder(store.root, title, created_at)
    second = _reserve_folder(store.root, title, created_at)

    assert first == store.root / f"2026-12-22_13h41_{name}"
    assert second == store.root / f"2026-12-22_13h41_{name}_2"


def test_import_enters_the_data_directory_only_when_published(store: VideoStore) -> None:
    folder = store.new_import()
    store.enqueue(folder, "Título", source_url="https://example.com/v")
    video_id = folder.id
    assert list(store.root.iterdir()) == []
    assert store.get(video_id).path == folder.path

    folder.publish()

    assert folder.path.parent == store.root
    assert folder.path.name.endswith("_Título")
    assert store.get(video_id).path == folder.path
    assert list(store.imports.iterdir()) == []


def test_only_failed_imports_are_discarded(store: VideoStore) -> None:
    failed_import, queued_import = store.new_import(), store.new_import()
    failed_video = store.new_folder("Video")
    for folder in (failed_import, queued_import, failed_video):
        store.enqueue(folder, "Video")
    for folder in (failed_import, failed_video):
        status = folder.read_status()
        status.state = State.FAILED
        folder.write_status(status)

    store.discard_failed_imports()

    assert {f.path for f in store.folders()} == {queued_import.path, failed_video.path}
