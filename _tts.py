"""Cartesia Sonic TTSProvider implementation with 24 kHz raw PCM streaming."""

from __future__ import annotations

import errno
import os
import secrets
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from hermes_sdk import Services
from hermes_sdk.providers import TTSProvider, interrupted, resolve_output_format

from ._constants import (
    API_KEY_ENV,
    CARTESIA_API_VERSION,
    DEFAULT_TTS_MODEL,
    DEFAULT_VOICE_ID,
    HTTP_CONNECT_TIMEOUT,
    HTTP_POOL_TIMEOUT,
    HTTP_READ_TIMEOUT,
    HTTP_WRITE_TIMEOUT,
    MAX_SPEED,
    MIN_SPEED,
    MP3_BIT_RATE,
    MP3_SAMPLE_RATE,
    PCM_STREAM_SAMPLE_RATE,
    PROVIDER_NAME,
    STARTER_VOICES,
    TTS_BYTES_URL,
    TTS_MODELS,
    VOICES_URL,
    WAV_SAMPLE_RATE,
)


def _clamp_speed(speed: float) -> float:
    return max(MIN_SPEED, min(MAX_SPEED, float(speed)))


def _output_format_spec(fmt: str) -> tuple[dict[str, Any], str]:
    """Return Cartesia output_format JSON and file extension for *fmt*."""
    normalized = (fmt or "").strip().lower().lstrip(".")
    if normalized == "pcm":
        return (
            {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": PCM_STREAM_SAMPLE_RATE,
            },
            ".pcm",
        )
    if normalized == "wav":
        return (
            {
                "container": "wav",
                "encoding": "pcm_s16le",
                "sample_rate": WAV_SAMPLE_RATE,
            },
            ".wav",
        )
    # Cartesia /tts/bytes supports mp3, wav, and raw. Coerce ogg/opus/flac/other to mp3.
    return (
        {
            "container": "mp3",
            "sample_rate": MP3_SAMPLE_RATE,
            "bit_rate": MP3_BIT_RATE,
        },
        ".mp3",
    )


def _commit_staged_file(
    staged_path: Path,
    requested_path: Path,
    desired_path: Path,
    ext: str,
) -> Path:
    """Atomically publish *staged_path* without clobbering an unchecked alternate-suffix file."""
    if desired_path == requested_path:
        os.replace(staged_path, desired_path)
        return desired_path

    candidates: list[Path] = [desired_path]
    for _ in range(16):
        candidates.append(desired_path.with_name(f"{desired_path.stem}-{secrets.token_hex(4)}{ext}"))

    for candidate in candidates:
        try:
            os.link(staged_path, candidate)
        except FileExistsError:
            continue
        except OSError as exc:
            if exc.errno in (errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP, errno.ENOTSUP):
                # Filesystem does not support hard links: keep the private staged file under a fresh name.
                return staged_path
            raise
        staged_path.unlink(missing_ok=True)
        return candidate

    return staged_path


def _ensure_extension(output_path: str, ext: str) -> str:
    path = Path(output_path)
    if path.suffix.lower() == ext.lower():
        return str(path)
    return str(path.with_suffix(ext))


def _auth_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Cartesia-Version": CARTESIA_API_VERSION,
    }


def _http_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        connect=HTTP_CONNECT_TIMEOUT,
        read=HTTP_READ_TIMEOUT,
        write=HTTP_WRITE_TIMEOUT,
        pool=HTTP_POOL_TIMEOUT,
    )


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.read().decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    if len(body) > 300:
        body = body[:300] + "..."
    return f"HTTP {response.status_code}: {body}" if body else f"HTTP {response.status_code}"


class CartesiaTTSProvider(TTSProvider):
    """Cartesia Sonic TTS backend with thread-safe 24 kHz int16le PCM streaming."""

    streams_pcm: bool = True
    stream_sample_rate: int | None = PCM_STREAM_SAMPLE_RATE

    def __init__(self, services: Services) -> None:
        self._services = services
        self._client_lock = threading.Lock()
        self._client: httpx.Client | None = None

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return "Cartesia Sonic"

    @property
    def voice_compatible(self) -> bool:
        return True

    def _api_key(self) -> str | None:
        try:
            raw = self._services.secrets.get(API_KEY_ENV)
        except Exception:
            return None
        if not isinstance(raw, str):
            return None
        key = raw.strip()
        return key or None

    def is_available(self) -> bool:
        return self._api_key() is not None

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "24 kHz PCM streaming",
            "tag": "API key",
            "env_vars": [
                {
                    "key": API_KEY_ENV,
                    "prompt": "Cartesia API key (sk_car_...)",
                    "url": "https://play.cartesia.ai/keys",
                }
            ],
        }

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(m) for m in TTS_MODELS]

    def default_model(self) -> str:
        return DEFAULT_TTS_MODEL

    def list_voices(self) -> list[dict[str, Any]]:
        return [dict(v) for v in STARTER_VOICES]

    def default_voice(self) -> str:
        return DEFAULT_VOICE_ID

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(
                    timeout=_http_timeout(),
                    follow_redirects=False,
                )
            return self._client

    def warm(self) -> None:
        if self.is_available():
            self._get_client()

    def release(self) -> None:
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None and not client.is_closed:
            client.close()

    def _build_payload(
        self,
        text: str,
        *,
        voice: str | None,
        model: str | None,
        speed: float | None,
        output_format: dict[str, Any],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        resolved_voice = (voice or "").strip() or self.default_voice()
        resolved_model = (model or "").strip() or self.default_model()
        payload: dict[str, Any] = {
            "model_id": resolved_model,
            "transcript": text,
            "voice": {"id": resolved_voice},
            "output_format": output_format,
        }
        language = extra.get("language")
        if isinstance(language, str) and language.strip():
            payload["language"] = language.strip()

        gen_config: dict[str, Any] = {}
        if speed is not None:
            gen_config["speed"] = _clamp_speed(speed)
        emotion = extra.get("emotion")
        if isinstance(emotion, str) and emotion.strip():
            gen_config["emotion"] = emotion.strip()
        if gen_config:
            payload["generation_config"] = gen_config
        return payload

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        speed: float | None = None,
        format: str = "mp3",
        **extra: Any,
    ) -> str:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(f"{API_KEY_ENV} is not configured.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot synthesize empty text.")

        resolved_fmt = resolve_output_format(format)
        fmt_spec, ext = _output_format_spec(resolved_fmt)
        requested_path = Path(output_path)
        desired_path = Path(_ensure_extension(output_path, ext))
        payload = self._build_payload(
            text,
            voice=voice,
            model=model,
            speed=speed,
            output_format=fmt_spec,
            extra=extra,
        )
        headers = {**_auth_headers(api_key), "Content-Type": "application/json"}
        client = self._get_client()

        staged_path: Path | None = None
        committed = False
        wrote_any = False
        try:
            with client.stream("POST", TTS_BYTES_URL, headers=headers, json=payload) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"Cartesia TTS failed: {_error_detail(resp)}")
                fd, raw_tmp = tempfile.mkstemp(
                    prefix=f".{desired_path.stem}-",
                    suffix=ext,
                    dir=str(desired_path.parent),
                )
                staged_path = Path(raw_tmp)
                with os.fdopen(fd, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=8192):
                        if interrupted():
                            raise RuntimeError("Cartesia TTS interrupted.")
                        if chunk:
                            fh.write(chunk)
                            wrote_any = True

            if not wrote_any:
                raise RuntimeError("Cartesia TTS returned an empty audio stream.")

            final_path = _commit_staged_file(staged_path, requested_path, desired_path, ext)
            committed = True
            return str(final_path)
        finally:
            if not committed and staged_path is not None:
                staged_path.unlink(missing_ok=True)

    def stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        format: str = "opus",
        **extra: Any,
    ) -> Iterator[bytes]:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(f"{API_KEY_ENV} is not configured.")
        if not isinstance(text, str) or not text.strip():
            return

        normalized_fmt = (format or "").strip().lower().lstrip(".")
        is_pcm = normalized_fmt == "pcm"
        fmt_spec, _ = _output_format_spec("pcm" if is_pcm else normalized_fmt)
        speed_raw = extra.get("speed")
        speed = float(speed_raw) if isinstance(speed_raw, (int, float)) else None
        payload = self._build_payload(
            text,
            voice=voice,
            model=model,
            speed=speed,
            output_format=fmt_spec,
            extra=extra,
        )
        headers = {**_auth_headers(api_key), "Content-Type": "application/json"}
        client = self._get_client()

        pending = b""
        with client.stream("POST", TTS_BYTES_URL, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Cartesia TTS stream failed: {_error_detail(resp)}")
            for chunk in resp.iter_bytes(chunk_size=4096):
                if interrupted():
                    return
                if not chunk:
                    continue
                if is_pcm:
                    # Keep yielded raw PCM chunks aligned to 2-byte int16le sample frames.
                    data = pending + chunk
                    usable = len(data) - (len(data) % 2)
                    if usable:
                        yield data[:usable]
                    pending = data[usable:]
                else:
                    yield chunk


def fetch_remote_voices(
    api_key: str,
    *,
    query: str | None = None,
    language: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Fetch voices from GET /voices for the CLI command."""
    params: dict[str, Any] = {"limit": max(1, min(100, int(limit)))}
    if query and query.strip():
        params["q"] = query.strip()
    if language and language.strip():
        params["language"] = language.strip()

    with httpx.Client(timeout=_http_timeout(), follow_redirects=False) as client:
        resp = client.get(VOICES_URL, headers=_auth_headers(api_key), params=params)
        if resp.status_code != 200:
            raise RuntimeError(f"Cartesia voices lookup failed: {_error_detail(resp)}")
        payload = resp.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]
