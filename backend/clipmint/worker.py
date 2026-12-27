"""Background worker: processes the queue, one video at a time.

It runs as its own process, started by the API, so that heavy work never blocks
requests. Run it by hand with ``python -m clipmint.worker``.
"""

import fcntl
import logging
import os
import time

from clipmint import config
from clipmint.errors import PipelineError
from clipmint.models import Stage, State
from clipmint.pipeline import runner
from clipmint.storage import VideoFolder, VideoStore

logger = logging.getLogger(__name__)

_POLL_SECONDS = 1.0
_PROGRESS_INTERVAL_SECONDS = 0.5


def recover_interrupted(store: VideoStore) -> None:
    """Put videos back in the queue if the previous worker died during them."""
    for folder in store.folders():
        status = folder.read_status()
        if status.state is State.RUNNING:
            status.state = State.QUEUED
            folder.write_status(status)


def run_once(store: VideoStore) -> bool:
    """Handle pending requests and at most one queued video.

    Returns:
        Whether there was a video to process.
    """
    for folder in store.folders():
        _handle_requests(folder)
    queued = store.next_queued()
    if queued is None:
        return False
    process_video(queued)
    return True


def process_video(folder: VideoFolder) -> None:
    """Run the pipeline on a video, keeping its status up to date."""
    last_write = 0.0

    def report(stage: Stage, progress: float) -> None:
        nonlocal last_write
        status = folder.read_status()
        now = time.monotonic()
        if stage is status.stage and now - last_write < _PROGRESS_INTERVAL_SECONDS:
            return
        last_write = now
        status.stage, status.progress = stage, progress
        folder.write_status(status)

    status = folder.read_status()
    status.state, status.stage, status.progress, status.error = State.RUNNING, None, 0.0, None
    folder.write_status(status)
    error: str | None = None
    try:
        runner.process(folder, report)
    except PipelineError as failure:
        logger.warning("Video %s failed: %s", folder.id, failure)
        error = str(failure)
    except Exception:
        # One broken video must not stop the queue.
        logger.exception("Unexpected failure in video %s", folder.id)
        error = "Erro inesperado. Veja os detalhes no terminal."

    status = folder.read_status()
    status.state = State.FAILED if error else State.DONE
    status.error = error
    folder.write_status(status)


def _handle_requests(folder: VideoFolder) -> None:
    """Apply what the user asked for since the last check."""
    status = folder.read_status()
    if folder.take_retry_request() and status.state is State.FAILED:
        status.state, status.error = State.QUEUED, None
        folder.write_status(status)

    if status.state is not State.DONE:
        return
    for index, layout in folder.layout_requests().items():
        try:
            runner.change_layout(folder, index, layout)
            status.error = None
        except PipelineError as failure:
            status.error = str(failure)
        except Exception:
            logger.exception("Could not change the layout of clip %d of %s", index, folder.id)
            status.error = "Erro inesperado. Veja os detalhes no terminal."
        folder.write_status(status)
        folder.clear_layout_request(index, layout)


def main() -> None:
    """Process the queue until the parent process exits."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    store = VideoStore(config.DATA_DIR)
    parent = os.getppid()
    with (config.DATA_DIR / ".worker.lock").open("w") as lock:
        # Two workers would process the same video twice.
        fcntl.flock(lock, fcntl.LOCK_EX)
        recover_interrupted(store)
        store.discard_failed_imports()
        while os.getppid() == parent:
            if not run_once(store):
                time.sleep(_POLL_SECONDS)


if __name__ == "__main__":
    main()
