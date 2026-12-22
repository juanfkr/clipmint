from pathlib import Path

import pytest

from clipmint.models import Clip, Layout, Method, State
from clipmint.storage import VideoNotFoundError, VideoStore, write_atomic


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
    folders = [store.new_folder() for _ in range(3)]
    for number, folder in enumerate(folders):
        store.enqueue(folder, f"Video {number}")
    first = folders[0].read_status()
    first.state = State.DONE
    folders[0].write_status(first)

    queued = store.next_queued()

    assert queued is not None
    assert queued.id == folders[1].id


def test_folder_without_status_is_invisible(store: VideoStore) -> None:
    folder = store.new_folder()

    assert store.folders() == []
    with pytest.raises(VideoNotFoundError):
        store.get(folder.id)


@pytest.mark.parametrize("video_id", ["../secret", "", ".", "ABCDEF123456", "0" * 12])
def test_get_rejects_malformed_or_unknown_ids(store: VideoStore, video_id: str) -> None:
    with pytest.raises(VideoNotFoundError):
        store.get(video_id)


def test_clips_round_trip(store: VideoStore) -> None:
    folder = store.new_folder()
    clip = Clip(index=1, start=0, end=42, title="Olá", score=80, method=Method.SPEECH)

    assert folder.read_clips() == []
    folder.write_clips([clip])

    assert folder.read_clips() == [clip]


def test_newer_layout_request_survives_clearing_an_older_one(store: VideoStore) -> None:
    folder = store.new_folder()
    folder.request_layout(1, Layout.FACE)
    folder.request_layout(1, Layout.FIT)

    folder.clear_layout_request(1, handled=Layout.FACE)
    assert folder.layout_requests() == {1: Layout.FIT}

    folder.clear_layout_request(1, handled=Layout.FIT)
    assert folder.layout_requests() == {}


def test_retry_request_is_consumed_once(store: VideoStore) -> None:
    folder = store.new_folder()
    folder.request_retry()

    assert folder.take_retry_request()
    assert not folder.take_retry_request()
