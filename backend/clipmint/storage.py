"""File-based storage: one folder per video, no database.

Layout of a video folder::

    data/<YYYY-MM-DD>_<HHhMM>_<video_title>/
        source.<ext>       original video
        status.json        VideoStatus
        audio.wav          16 kHz mono audio
        transcript.json    Transcript
        clips.json         list of Clip
        clips/01.mp4       rendered clips
        requests/          commands left by the API for the worker

After a video is created, only the worker writes its JSON files. The API leaves
requests instead, so the two processes never overwrite each other.

Videos imported from the web start in ``.data-imports/``, next to the data directory,
and only move into it once downloaded. Failed downloads therefore never reach it.
"""

import contextlib
import os
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from clipmint.models import Clip, ClipEdit, State, Transcript, VideoStatus

# Linux allows 255 bytes per name, and a character takes up to 4.
_MAX_TITLE_LENGTH = 55
# Files saved by YTSave carry the site, the video ID, a counter and the resolution.
_YTSAVE_NAME = re.compile(r"YTSave\.to_YouTube_Media_.{11}_(.+)_\d+_\d+p")
_CLIPS = TypeAdapter(list[Clip])


class VideoNotFoundError(LookupError):
    """Raised when no video has the given ID."""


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


def _folder_name(title: str, created_at: datetime) -> str:
    """Build a readable name without spaces that sorts by date, in local time."""
    if match := _YTSAVE_NAME.fullmatch(title):
        title = match[1].replace("-", " ")
    title = " ".join(re.sub(r"[^\w\-]|_", " ", title).split())
    if len(title) > _MAX_TITLE_LENGTH:
        # Drop the word cut in half, unless there is only one.
        title = title[: _MAX_TITLE_LENGTH + 1].rpartition(" ")[0] or title[:_MAX_TITLE_LENGTH]
    title = title.strip(" -").replace(" ", "_") or "Vídeo"
    return f"{created_at.astimezone():%Y-%m-%d_%Hh%M}_{title}"


def _reserve_folder(root: Path, title: str, created_at: datetime) -> Path:
    """Create an empty folder for a video, numbering it if the name is in use."""
    name = _folder_name(title, created_at)
    path, copy = root / name, 1
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            copy += 1
            path = root / f"{name}_{copy}"


class VideoFolder:
    """Typed access to the files of one video."""

    def __init__(self, path: Path, library: Path | None = None) -> None:
        """Wrap an existing folder; ``library`` is where an import goes once downloaded."""
        self.library = library
        self._set_path(path)

    def _set_path(self, path: Path) -> None:
        self.path = path
        self.status_path = path / "status.json"
        self.audio_path = path / "audio.wav"
        self.transcript_path = path / "transcript.json"
        self.clips_path = path / "clips.json"
        self.clips_dir = path / "clips"
        self.requests_dir = path / "requests"

    @property
    def id(self) -> str:
        """Identifier of the video, which stays the same if the folder is renamed."""
        return self.read_status().id

    def publish(self) -> None:
        """Move a downloaded import into the data directory, named after its date and title."""
        if self.library is None:
            return
        status = self.read_status()
        target = _reserve_folder(self.library, status.title, status.created_at)
        self.path.rename(target)  # Atomically replaces the empty folder.
        self.library = None
        self._set_path(target)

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

    def request_edit(self, index: int, edit: ClipEdit) -> None:
        """Ask the worker to render a clip again with other settings."""
        self._write_request(f"clip-{index:02d}", edit.model_dump_json())

    def edit_requests(self) -> dict[int, ClipEdit]:
        """Return the pending edits, keyed by clip index."""
        return {
            int(path.name.removeprefix("clip-")): ClipEdit.model_validate_json(path.read_bytes())
            for path in sorted(self.requests_dir.glob("clip-*"))
        }

    def clear_edit_request(self, index: int, handled: ClipEdit) -> None:
        """Remove a handled edit, unless the user has changed it since."""
        if self.edit_requests().get(index) == handled:
            (self.requests_dir / f"clip-{index:02d}").unlink()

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
        # A sibling is on the same disk, so a finished download moves in one step.
        self.imports = root.with_name(f".{root.name}-imports")
        root.mkdir(parents=True, exist_ok=True)

    def new_folder(self, title: str) -> VideoFolder:
        """Create an empty folder; it stays invisible until it has a status."""
        return VideoFolder(_reserve_folder(self.root, title, datetime.now(UTC)))

    def new_import(self) -> VideoFolder:
        """Create an empty folder for a download, outside the data directory."""
        path = self.imports / uuid.uuid4().hex[:12]
        path.mkdir(parents=True)
        return VideoFolder(path, library=self.root)

    def discard_failed_imports(self) -> None:
        """Delete the downloads that failed."""
        for folder in self.folders():
            if folder.library is not None and folder.read_status().state is State.FAILED:
                shutil.rmtree(folder.path)

    def enqueue(
        self, folder: VideoFolder, title: str, source_url: str | None = None, terms: str = ""
    ) -> None:
        """Write the first status of a video, which makes it visible to the worker."""
        folder.write_status(
            VideoStatus(
                id=uuid.uuid4().hex[:12],
                title=title,
                source_url=source_url,
                terms=terms.strip(),
                created_at=datetime.now(UTC),
            )
        )

    def get(self, video_id: str) -> VideoFolder:
        """Return the folder of a video.

        Raises:
            VideoNotFoundError: If the ID is unknown.
        """
        for folder, status in self._entries():
            if status.id == video_id:
                return folder
        raise VideoNotFoundError(video_id)

    def folders(self) -> list[VideoFolder]:
        """Return every video, oldest first."""
        entries = sorted(self._entries(), key=lambda entry: entry[1].created_at)
        return [folder for folder, _ in entries]

    def next_queued(self) -> VideoFolder | None:
        """Return the oldest queued video, if any."""
        return next((f for f in self.folders() if f.read_status().state is State.QUEUED), None)

    def _entries(self) -> list[tuple[VideoFolder, VideoStatus]]:
        # Imports come first: one that moves during the listing is still found in the root.
        found = [VideoFolder(p.parent, self.root) for p in self.imports.glob("*/status.json")]
        found += [VideoFolder(p.parent) for p in self.root.glob("*/status.json")]
        entries = []
        for folder in found:
            with contextlib.suppress(FileNotFoundError):  # Moved or deleted meanwhile.
                entries.append((folder, folder.read_status()))
        return entries
