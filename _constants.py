"""Verified Cartesia API constants (Cartesia-Version: 2026-08-14)."""

from __future__ import annotations

CARTESIA_API_BASE = "https://api.cartesia.ai"
CARTESIA_WS_BASE = "wss://api.cartesia.ai"
CARTESIA_API_VERSION = "2026-08-14"

API_KEY_ENV = "CARTESIA_API_KEY"
PROVIDER_NAME = "cartesia"

TTS_BYTES_URL = f"{CARTESIA_API_BASE}/tts/bytes"
VOICES_URL = f"{CARTESIA_API_BASE}/voices"
STT_BATCH_URL = f"{CARTESIA_API_BASE}/stt"
STT_WS_URL = f"{CARTESIA_WS_BASE}/stt/websocket"

DEFAULT_TTS_MODEL = "sonic-3.6"
TTS_MODELS: tuple[dict[str, str], ...] = (
    {"id": "sonic-3.6", "display": "Sonic 3.6 (latest)"},
    {"id": "sonic-3.5", "display": "Sonic 3.5"},
    {"id": "sonic-3", "display": "Sonic 3"},
    {"id": "sonic-latest", "display": "Sonic Latest (alias)"},
)

DEFAULT_VOICE_ID = "6ccbfb76-1fc6-48f7-b71d-91ac6298247b"
STARTER_VOICES: tuple[dict[str, str], ...] = (
    {
        "id": "6ccbfb76-1fc6-48f7-b71d-91ac6298247b",
        "display": "Tessa (Expressive)",
        "language": "en",
        "gender": "feminine",
    },
    {
        "id": "a0e99841-438c-4a64-b679-ae501e7d6091",
        "display": "Barbershop Man",
        "language": "en",
        "gender": "masculine",
    },
    {
        "id": "79a125e8-cd45-4c13-8a67-188112f4dd22",
        "display": "British Lady",
        "language": "en",
        "gender": "feminine",
    },
    {
        "id": "694f9389-aac1-45b6-b726-9d9369183238",
        "display": "Sarah (Soothing)",
        "language": "en",
        "gender": "feminine",
    },
)

PCM_STREAM_SAMPLE_RATE = 24000
MP3_SAMPLE_RATE = 44100
MP3_BIT_RATE = 128000
WAV_SAMPLE_RATE = 24000

MIN_SPEED = 0.6
MAX_SPEED = 1.5

DEFAULT_STT_BATCH_MODEL = "ink-whisper"
DEFAULT_STT_STREAM_MODEL = "ink-2"
STT_STREAM_SAMPLE_RATE = 16000
STT_STREAM_ENCODING = "pcm_s16le"

STT_MODELS: tuple[dict[str, str], ...] = (
    {"id": "ink-2", "display": "Ink 2 (realtime streaming)"},
    {"id": "ink-preview", "display": "Ink Preview (44 languages, streaming)"},
    {"id": "ink-whisper", "display": "Ink Whisper (batch & streaming)"},
)

HTTP_CONNECT_TIMEOUT = 15.0
HTTP_READ_TIMEOUT = 60.0
HTTP_WRITE_TIMEOUT = 30.0
HTTP_POOL_TIMEOUT = 15.0

WS_OPEN_TIMEOUT = 10.0
WS_FINALIZE_TIMEOUT = 15.0
WS_CLOSE_TIMEOUT = 3.0
