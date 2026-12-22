"""File-based storage: one folder per video, no database.

Layout of a video folder::

    data/<video_id>/
        source.<ext>       original video
        status.json        VideoStatus
        audio.wav          16 kHz mono audio
        transcript.json    Transcript
        clips.json         list of Clip
        clips/01.mp4       rendered clips
        requests/          commands left by the API for the worker

After a video is created, only the worker writes its JSON files. The API leaves
requests instead, so the two processes never overwrite each other.
"""

import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from clipmint.models import Clip, Layout, State, Transcript, VideoStatus

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_CLIPS = TypeAdapter(list[Clip])


class VideoNotFoundError(LookupError):
    """Raised when a video ID is malformed or has no folder."""


def write_atomic(path: Path, content: bytes) -> None:
    """Replace a file so that readers see the old or the new content, never a mix."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class VideoFolder:
    """Typed access to the files of one video."""

    def __init__(self, path: Path) -> None:
        """Wrap an existing video folder."""
        self.path = path
        self.status_path = path / "status.json"
        self.audio_path = path / "audio.wav"
        self.transcript_path = path / "transcript.json"
        self.clips_path = path / "clips.json"
        self.clips_dir = path / "clips"
        self.requests_dir = path / "requests"

    @property
    def id(self) -> str:
        """Identifier of the video, which is also the folder name."""
        return self.path.name

    @property
    def source_path(self) -> Path | None:
        """The imported video, or None if the import has not finished."""
        return next(iter(sorted(self.path.glob("source.*"))), None)

    def clip_path(self, index: int) -> Path:
        """Return where the rendered clip with this index is stored."""
        return self.clips_dir / f"{index:02d}.mp4"

    def read_status(self) -> VideoStatus:
        """Load the current status."""
        return VideoStatus.model_validate_json(self.status_path.read_bytes())

    def write_status(self, status: VideoStatus) -> None:
        """Save the current status."""
        self._write_model(self.status_path, status)

    def read_transcript(self) -> Transcript:
        """Load the transcript."""
        return Transcript.model_validate_json(self.transcript_path.read_bytes())

    def write_transcript(self, transcript: Transcript) -> None:
        """Save the transcript."""
        self._write_model(self.transcript_path, transcript)

    def read_clips(self) -> list[Clip]:
        """Load the selected clips, or an empty list before the selection."""
        if not self.clips_path.exists():
            return []
        return _CLIPS.validate_json(self.clips_path.read_bytes())

    def write_clips(self, clips: list[Clip]) -> None:
        """Save the selected clips."""
        write_atomic(self.clips_path, _CLIPS.dump_json(clips, indent=2))

    def request_retry(self) -> None:
        """Ask the worker to resume a failed video."""
        self._write_request("retry", "")

    def take_retry_request(self) -> bool:
        """Consume a pending retry request, if there is one."""
        path = self.requests_dir / "retry"
        if not path.exists():
            return False
        path.unlink()
        return True

    def request_layout(self, index: int, layout: Layout) -> None:
        """Ask the worker to render a clip again with another layout."""
        self._write_request(f"layout-{index:02d}", layout.value)

    def layout_requests(self) -> dict[int, Layout]:
        """Return the pending layout changes, keyed by clip index."""
        return {
            int(path.name.removeprefix("layout-")): Layout(path.read_text())
            for path in sorted(self.requests_dir.glob("layout-*"))
        }

    def clear_layout_request(self, index: int, handled: Layout) -> None:
        """Remove a handled layout request, unless the user has changed it since."""
        if self.layout_requests().get(index) == handled:
            (self.requests_dir / f"layout-{index:02d}").unlink()

    def _write_request(self, name: str, content: str) -> None:
        self.requests_dir.mkdir(exist_ok=True)
        write_atomic(self.requests_dir / name, content.encode())

    @staticmethod
    def _write_model(path: Path, model: BaseModel) -> None:
        write_atomic(path, model.model_dump_json(indent=2).encode())


class VideoStore:
    """Collection of all video folders."""

    def __init__(self, root: Path) -> None:
        """Use ``root`` as the data directory, creating it if needed."""
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def new_folder(self) -> VideoFolder:
        """Create an empty folder; it stays invisible until it has a status."""
        path = self.root / uuid.uuid4().hex[:12]
        path.mkdir()
        return VideoFolder(path)

    def enqueue(self, folder: VideoFolder, title: str, source_url: str | None = None) -> None:
        """Write the first status of a video, which makes it visible to the worker."""
        folder.write_status(
            VideoStatus(
                id=folder.id,
                title=title,
                source_url=source_url,
                created_at=datetime.now(UTC),
            )
        )

    def get(self, video_id: str) -> VideoFolder:
        """Return the folder of a video.

        Raises:
            VideoNotFoundError: If the ID is malformed or unknown.
        """
        folder = VideoFolder(self.root / video_id)
        if not _ID_PATTERN.fullmatch(video_id) or not folder.status_path.exists():
            raise VideoNotFoundError(video_id)
        return folder

    def folders(self) -> list[VideoFolder]:
        """Return every video, oldest first."""
        found = [VideoFolder(p.parent) for p in self.root.glob("*/status.json")]
        return sorted(found, key=lambda folder: folder.read_status().created_at)

    def next_queued(self) -> VideoFolder | None:
        """Return the oldest queued video, if any."""
        return next((f for f in self.folders() if f.read_status().state is State.QUEUED), None)
