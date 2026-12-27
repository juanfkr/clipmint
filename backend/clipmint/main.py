"""HTTP API and static files of the web app."""

import asyncio
import contextlib
import logging
import os
import re
import shutil
import signal
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from clipmint import config
from clipmint.models import Clip, ClipEdit, Sentence, State, VideoStatus
from clipmint.pipeline.ingest import is_supported_url
from clipmint.storage import VideoFolder, VideoNotFoundError, VideoStore

logger = logging.getLogger(__name__)

_WORKER_RESTART_SECONDS = 2.0


class UrlImport(BaseModel):
    """Request to import a video from the web."""

    url: str
    terms: str = ""


class VideoView(BaseModel):
    """A video as shown in the interface."""

    status: VideoStatus
    clips: list[Clip]
    pending_edits: dict[int, ClipEdit]


async def _keep_worker_running() -> None:
    """Run the worker process, restarting it if it dies."""
    while True:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "clipmint.worker", start_new_session=True
        )
        try:
            code = await process.wait()
            logger.error("The worker exited with code %d; restarting", code)
        finally:
            # The worker leads its own group, so this also stops ffmpeg and Whisper.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        await asyncio.sleep(_WORKER_RESTART_SECONDS)


@contextlib.asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Tie the lifetime of the worker to that of the server."""
    task = asyncio.create_task(_keep_worker_running())
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def get_store() -> VideoStore:
    """Provide the video store; replaced in tests."""
    return VideoStore(config.DATA_DIR)


Store = Annotated[VideoStore, Depends(get_store)]


def get_folder(video_id: str, store: Store) -> VideoFolder:
    """Resolve the video in the path, or answer 404."""
    try:
        return store.get(video_id)
    except VideoNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Vídeo não encontrado.") from error


Folder = Annotated[VideoFolder, Depends(get_folder)]

app = FastAPI(title="ClipMint", lifespan=_lifespan)
# Without this, a website could reach the API by pointing its own domain to 127.0.0.1.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


def _view(folder: VideoFolder) -> VideoView:
    return VideoView(
        status=folder.read_status(),
        clips=folder.read_clips(),
        pending_edits=folder.edit_requests(),
    )


@app.get("/api/videos")
def list_videos(store: Store) -> list[VideoView]:
    """List every video, newest first."""
    views = []
    for folder in reversed(store.folders()):
        # A finished download may move just now; the next poll shows it again.
        with contextlib.suppress(FileNotFoundError):
            views.append(_view(folder))
    return views


@app.post("/api/videos", status_code=status.HTTP_201_CREATED)
def import_url(body: UrlImport, store: Store) -> VideoView:
    """Queue a video to be downloaded from the web."""
    url = body.url.strip()
    if not is_supported_url(url):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Use um endereço que comece com http:// ou https://.",
        )
    folder = store.new_import()
    store.enqueue(folder, title=url, source_url=url, terms=body.terms)
    return _view(folder)


@app.put("/api/videos/upload", status_code=status.HTTP_201_CREATED)
async def upload(filename: str, request: Request, store: Store, terms: str = "") -> VideoView:
    """Queue an uploaded video, sent as the raw request body.

    A raw body goes straight to its final disk, while a multipart form would first
    be stored whole in the temporary directory.
    """
    name = Path(filename)
    suffix = name.suffix.lower() if re.fullmatch(r"\.[a-z0-9]{1,5}", name.suffix.lower()) else ""
    title = name.stem or "Vídeo"
    folder = store.new_folder(title)
    partial = folder.path / "upload.part"
    try:
        with partial.open("wb") as file:
            async for chunk in request.stream():
                await asyncio.to_thread(file.write, chunk)
        partial.replace(folder.path / f"source{suffix or '.video'}")
        store.enqueue(folder, title=title, terms=terms)
    except BaseException:  # Includes the client giving up halfway.
        shutil.rmtree(folder.path)
        raise
    return _view(folder)


@app.post("/api/videos/{video_id}/retry", status_code=status.HTTP_202_ACCEPTED)
def retry(folder: Folder) -> None:
    """Resume a failed video from the stage that failed."""
    if folder.read_status().state is not State.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Este vídeo não falhou.")
    folder.request_retry()


@app.get("/api/videos/{video_id}/sentences")
def list_sentences(folder: Folder) -> list[Sentence]:
    """List what is said in the video, to help choosing where a clip starts and ends."""
    if not folder.transcript_path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "O vídeo ainda não foi transcrito.")
    return folder.read_transcript().sentences


@app.put("/api/videos/{video_id}/clips/{index}", status_code=status.HTTP_202_ACCEPTED)
def edit_clip(index: int, body: ClipEdit, folder: Folder) -> None:
    """Queue a new render of a clip with other times, layout or pauses."""
    if all(clip.index != index for clip in folder.read_clips()):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Clip não encontrado.")
    folder.request_edit(index, body)


@app.get("/api/videos/{video_id}/clips/{index}/file")
def clip_file(index: int, folder: Folder, download: bool = False) -> FileResponse:
    """Play a rendered clip, or download it with a readable name."""
    clip = next((c for c in folder.read_clips() if c.index == index), None)
    path = folder.clip_path(index)
    if clip is None or not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Clip não encontrado.")
    title = re.sub(r"[^\w\- ]", "", clip.title).strip()[:80] or "clip"
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"{index:02d} {title}.mp4",
        content_disposition_type="attachment" if download else "inline",
    )


if config.FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
