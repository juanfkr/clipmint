"""Measure whether transcription and clip selection fit on this machine.

Runs Whisper and then a local LLM, one after the other, on the first minutes of
a video. Reports elapsed time and the lowest amount of free memory observed.

Usage:
    uv run python scripts/benchmark.py VIDEO [--minutes 3] [--whisper small]
"""

import argparse
import multiprocessing as mp
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
WINDOW_SECONDS = 300
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "start_id": {"type": "integer"},
                    "end_id": {"type": "integer"},
                    "title": {"type": "string"},
                    "score": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["start_id", "end_id", "title", "score"],
            },
        }
    },
    "required": ["clips"],
}

type Segment = tuple[float, float, str]


def available_mb() -> int:
    """Return the memory available to new processes, in MiB."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def measure[T](label: str, action: Callable[[], T]) -> T:
    """Run an action while sampling free memory, then print a summary."""
    before = lowest = available_mb()
    done = threading.Event()

    def sample() -> None:
        nonlocal lowest
        while not done.wait(0.5):
            lowest = min(lowest, available_mb())

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    started = time.perf_counter()
    try:
        return action()
    finally:
        done.set()
        sampler.join()
        elapsed = time.perf_counter() - started
        print(f"[{label}] {elapsed:.1f}s | available: {before} MB -> lowest {lowest} MB")


def transcribe(audio: Path, model_name: str) -> list[Segment]:
    """Transcribe an audio file; meant to run in a disposable process."""
    import numpy as np
    from faster_whisper import WhisperModel

    # Decoding here avoids faster-whisper's PyAV path, which breaks on recent PyAV.
    with wave.open(str(audio)) as file:
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
    samples = pcm.astype(np.float32) / 32768

    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
    segments, _ = model.transcribe(samples, vad_filter=True, word_timestamps=True)
    return [(s.start, s.end, s.text.strip()) for s in segments]


def select(segments: list[Segment], model_name: str) -> dict[str, Any]:
    """Ask the local LLM for the best excerpts of one transcript window."""
    window = [s for s in segments if s[0] < WINDOW_SECONDS]
    lines = "\n".join(f"[{i}] ({s:.0f}s) {text}" for i, (s, _, text) in enumerate(window))
    prompt = (
        "Pick up to 3 self-contained excerpts of 30 to 90 seconds that would work as "
        "short clips. Refer to sentences by their [id]. Write titles in the language of "
        f"the transcript.\n\n{lines}"
    )
    response = httpx.post(
        OLLAMA_URL,
        timeout=1800,
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "format": SCHEMA,
            "think": False,
            "stream": False,
            "keep_alive": 0,
            "options": {"num_ctx": 4096, "num_predict": 600, "temperature": 0.2},
        },
    )
    response.raise_for_status()
    body: dict[str, Any] = response.json()
    return body


def main() -> None:
    """Parse arguments and run both measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--minutes", type=int, default=3)
    parser.add_argument("--whisper", default="small")
    parser.add_argument("--llm", default="qwen3.5:4b")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        audio = Path(folder) / "audio.wav"
        command = ["ffmpeg", "-v", "error", "-i", str(args.video), "-t", str(args.minutes * 60)]
        subprocess.run([*command, "-vn", "-ac", "1", "-ar", "16000", str(audio)], check=True)
        with mp.get_context("spawn").Pool(1) as pool:
            segments: list[Segment] = measure(
                f"whisper {args.whisper}",
                lambda: pool.apply(transcribe, (audio, args.whisper)),
            )

    for start, end, text in segments[:8]:
        print(f"  {start:6.1f}-{end:6.1f} {text}")
    body = measure(f"llm {args.llm}", lambda: select(segments, args.llm))
    seconds = 1e9
    print(
        f"  load {body['load_duration'] / seconds:.1f}s | "
        f"prompt {body['prompt_eval_count']} tokens in "
        f"{body['prompt_eval_duration'] / seconds:.1f}s | "
        f"output {body['eval_count']} tokens in {body['eval_duration'] / seconds:.1f}s"
    )
    print(body["message"]["content"])


if __name__ == "__main__":
    main()
