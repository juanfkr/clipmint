"""Bring a source video into its folder and extract the audio."""

import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yt_dlp

from clipmint import config
from clipmint.errors import PipelineError
from clipmint.media import MediaInfo, ProgressCallback, probe, run_ffmpeg


def is_supported_url(url: str) -> bool:
    """Accept only web addresses, never local files or other protocols."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in {"http", "https"} and bool(parts.hostname)


def download(url: str, folder: Path, on_progress: ProgressCallback) -> str:
    """Download a video as ``source.<ext>`` and return its title.

    Raises:
        PipelineError: If the URL is unsupported, is not a single video or fails.
    """
    if not is_supported_url(url):
        raise PipelineError("Use um endereço que comece com http:// ou https://.")

    def report(event: dict[str, Any]) -> None:
        total = event.get("total_bytes") or event.get("total_bytes_estimate")
        if event["status"] == "downloading" and total:
            on_progress(min(1.0, event["downloaded_bytes"] / total))

    # Partial files stay in their own folder, so that source.* is always complete.
    partial = folder / "download"
    limit = f"[height<={config.MAX_DOWNLOAD_HEIGHT}]"
    options: dict[str, Any] = {
        "format": f"bv*{limit}+ba/b{limit}/b",
        "merge_output_format": "mkv",
        "outtmpl": str(partial / "source.%(ext)s"),
        "noplaylist": True,
        "js_runtimes": {"node": {}, "deno": {}},
        "progress_hooks": [report],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    if config.COOKIES_FROM_BROWSER:
        options["cookiesfrombrowser"] = (config.COOKIES_FROM_BROWSER,)
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=False, process=False)
            if info is None or info.get("_type") in {"playlist", "multi_video"}:
                raise PipelineError("O endereço é de uma lista. Use o de um único vídeo.")
            if info.get("is_live"):
                raise PipelineError("Transmissões ao vivo não são aceitas. Espere terminar.")
            info = downloader.extract_info(url)
    except yt_dlp.utils.DownloadError as error:
        if "not a bot" in str(error):
            raise PipelineError(
                "O YouTube pediu login para liberar este vídeo. Baixe-o e envie o arquivo, "
                "ou veja no README como usar os cookies do navegador."
            ) from error
        raise PipelineError(f"Não foi possível baixar o vídeo: {error}") from error

    downloaded = [p for p in partial.glob("source.*") if p.suffix not in {".part", ".ytdl"}]
    if len(downloaded) != 1:
        raise PipelineError("O download não gerou um arquivo de vídeo.")
    downloaded[0].replace(folder / downloaded[0].name)
    shutil.rmtree(partial)
    return str(info.get("title") or url)


def check_source(source: Path) -> MediaInfo:
    """Read the video properties and reject videos that cannot produce clips."""
    info = probe(source)
    if info.duration < config.MIN_CLIP_SECONDS:
        raise PipelineError(
            f"O vídeo precisa ter pelo menos {config.MIN_CLIP_SECONDS:.0f} segundos."
        )
    if not info.has_audio:
        raise PipelineError("O vídeo não tem áudio, que é necessário para escolher os trechos.")
    return info


def extract_audio(
    source: Path, output: Path, duration: float, on_progress: ProgressCallback
) -> None:
    """Extract the audio as a 16 kHz mono WAV, the format Whisper expects."""
    temporary = output.with_suffix(".tmp.wav")
    try:
        run_ffmpeg(
            ["-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", "16000", str(temporary)],
            duration,
            on_progress,
        )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
