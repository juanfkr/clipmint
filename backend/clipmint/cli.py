"""Command-line entry point."""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

import uvicorn

from clipmint import config
from clipmint.errors import PipelineError
from clipmint.models import Stage
from clipmint.pipeline import runner
from clipmint.storage import VideoFolder, VideoStore


def main() -> None:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(prog="clipmint", description="Long videos to vertical clips.")
    commands = parser.add_subparsers(dest="command", required=True)
    process = commands.add_parser("process", help="process one video in the terminal")
    process.add_argument("source", help="path or URL of the video")
    process.add_argument("--terms", default="", help="names and jargon said in the video")
    commands.add_parser("serve", help="start the web app")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command == "process":
        sys.exit(_process(args.source, args.terms))
    uvicorn.run("clipmint.main:app", host=config.HOST, port=config.PORT, access_log=False)


def _process(source: str, terms: str) -> int:
    """Process one video now, without the worker, and return the exit code."""
    folder = _create_folder(VideoStore(config.DATA_DIR), source, terms)

    def show(stage: Stage, progress: float) -> None:
        print(f"\r{stage:<12}{progress:4.0%}", end="", flush=True)

    try:
        runner.process(folder, show)
    except PipelineError as error:
        print(f"\nError: {error}", file=sys.stderr)
        if folder.library is not None:  # The download failed, so there is nothing to keep.
            shutil.rmtree(folder.path)
        return 1
    print(f"\nFolder: {folder.path}")
    for clip in folder.read_clips():
        print(
            f"{folder.clip_path(clip.index)}  {clip.duration:.0f}s  "
            f"{clip.score:3d}  {clip.layout}  {clip.title}"
        )
    return 0


def _create_folder(store: VideoStore, source: str, terms: str) -> VideoFolder:
    """Register a URL or link a local file without copying it."""
    if "://" in source:
        folder = store.new_import()
        store.enqueue(folder, source, source_url=source, terms=terms)
    else:
        path = Path(source).resolve(strict=True)
        folder = store.new_folder(path.stem)
        os.symlink(path, folder.path / f"source{path.suffix}")
        store.enqueue(folder, path.stem, terms=terms)
    return folder


if __name__ == "__main__":
    main()
