"""Every tunable value of the application, in one place."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CLIPMINT_DATA_DIR", PROJECT_ROOT / "data"))
MODELS_DIR = Path(os.environ.get("CLIPMINT_MODELS_DIR", PROJECT_ROOT / "models"))
FRONTEND_DIR = PROJECT_ROOT / "frontend" / "dist"

# Server. The API has no authentication, so it must only listen on localhost.
HOST = "127.0.0.1"
PORT = 8000

# Clips
MIN_CLIP_SECONDS = 30.0
MAX_CLIP_SECONDS = 90.0
MAX_CLIPS = 8
# Limits when the user sets the times by hand. Shorts accept up to 3 minutes.
MIN_EDIT_SECONDS = 3.0
MAX_EDIT_SECONDS = 180.0

# Transcription
WHISPER_MODEL = "small"
WHISPER_THREADS = 4

# Selection with the local LLM
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = "qwen3.5:4b"
LLM_CONTEXT_TOKENS = 4096
LLM_MAX_OUTPUT_TOKENS = 600
LLM_TIMEOUT_SECONDS = 1800.0
LLM_ATTEMPTS = 2
WINDOW_SECONDS = 300.0
WINDOW_OVERLAP_SECONDS = 60.0
CLIPS_PER_WINDOW = 3
# Videos below this rate have too little speech for the LLM and are rejected.
MIN_WORDS_PER_MINUTE = 40.0

# Output video
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
CAMERA_PANEL_HEIGHT = 768
MAX_DOWNLOAD_HEIGHT = 1080

# Name of a browser (such as "firefox") whose cookies are used for downloads. YouTube
# sometimes requires a login. Off by default, since it exposes the user's sessions.
COOKIES_FROM_BROWSER = os.environ.get("CLIPMINT_COOKIES_FROM_BROWSER")

# Face detection (YuNet, MIT license), pinned to a commit and verified by hash.
FACE_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4/"
    "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
)
FACE_MODEL_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
