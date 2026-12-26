"""Cartesia Ink TranscriptionProvider with batch HTTP and 16 kHz WebSocket streaming."""

from __future__ import annotations

import json
import mimetypes
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from hermes_sdk import Services
from hermes_sdk.providers import TranscriptionProvider, TranscriptionStreamSession

from ._constants import (
    API_KEY_ENV,
    CARTESIA_API_VERSION,
    DEFAULT_STT_BATCH_MODEL,
    DEFAULT_STT_STREAM_MODEL,
    HTTP_CONNECT_TIMEOUT,
    HTTP_POOL_TIMEOUT,
    HTTP_READ_TIMEOUT,
    HTTP_WRITE_TIMEOUT,
    PROVIDER_NAME,
    STT_BATCH_URL,
    STT_MODELS,
    STT_STREAM_ENCODING,
    STT_STREAM_SAMPLE_RATE,
    STT_WS_URL,
    WS_CLOSE_TIMEOUT,
    WS_FINALIZE_TIMEOUT,
    WS_OPEN_TIMEOUT,
)


def _ok(transcript: str) -> dict[str, Any]:
    return {
        "success": True,
        "transcript": transcript,
        "provider": PROVIDER_NAME,
    }


def _err(message: str) -> dict[str, Any]:
    return {
        "success": False,
        "transcript": "",
        "provider": PROVIDER_NAME,
        "error": message,
    }


def _base_language(language: str | None) -> str | None:
    if not isinstance(language, str):
        return None
    cleaned = language.strip()
    if not cleaned:
        return None
    return cleaned.split("-", 1)[0].split("_", 1)[0].lower()


def _build_ws_url(model: str, language: str | None) -> str:
    params: list[tuple[str, str]] = [
        ("model", model),
        ("encoding", STT_STREAM_ENCODING),
        ("sample_rate", str(STT_STREAM_SAMPLE_RATE)),
        ("cartesia_version", CARTESIA_API_VERSION),
    ]
    lang = _base_language(language)
    if lang:
        # Per Cartesia /stt/websocket AsyncAPI (2026-08-14):
        # - ink-whisper takes 'language'
        # - ink-preview takes 'language_hint'
        # - ink-2 auto-detects and rejects 'language_hint'
        if model == "ink-whisper":
            params.append(("language", lang))
        elif model == "ink-preview":
            params.append(("language_hint", lang))
    return f"{STT_WS_URL}?{urlencode(params)}"


class CartesiaStreamSession(TranscriptionStreamSession):
    """Single-use live WebSocket session for 16 kHz mono s16le PCM."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_STT_STREAM_MODEL,
        language: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._done_event = threading.Event()
        self._final_parts: list[str] = []
        self._interim: str = ""
        self._error: str | None = None
        self._closed = False
        self._result: dict[str, Any] | None = None

        url = _build_ws_url(model, language)
        self._ws = ws_connect(
            url,
            additional_headers={"Authorization": f"Bearer {api_key}"},
            open_timeout=WS_OPEN_TIMEOUT,
            close_timeout=WS_CLOSE_TIMEOUT,
        )
        self._reader = threading.Thread(
            target=self._read_loop,
            name="cartesia-stt-reader",
            daemon=True,
        )
        self._reader.start()

    def _read_loop(self) -> None:
        try:
            for raw in self._ws:
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")
                if msg_type == "transcript":
                    text = msg.get("text")
                    if isinstance(text, str):
                        with self._lock:
                            if msg.get("is_final"):
                                # Per Cartesia docs, concatenate is_final deltas without stripping whitespace.
                                self._final_parts.append(text)
                                self._interim = ""
                            else:
                                self._interim = text
                elif msg_type in ("flush_done", "done"):
                    self._done_event.set()
                    if msg_type == "done":
                        break
                elif msg_type == "error":
                    err_msg = msg.get("message") or msg.get("error") or "Cartesia STT stream error"
                    with self._lock:
                        self._error = str(err_msg)
                    self._done_event.set()
                    break
        except ConnectionClosed:
            self._done_event.set()
        except Exception as exc:
            with self._lock:
                if self._error is None:
                    self._error = f"Cartesia STT stream read failed: {exc}"
            self._done_event.set()

    def push_audio(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            if self._closed or self._error is not None:
                return
        try:
            self._ws.send(bytes(chunk))
        except Exception as exc:
            with self._lock:
                if self._error is None:
                    self._error = f"Cartesia STT stream send failed: {exc}"
            self._done_event.set()

    def partial_transcript(self) -> str:
        with self._lock:
            return ("".join(self._final_parts) + self._interim).strip()

    def finalize(self) -> dict[str, Any]:
        with self._lock:
            if self._result is not None:
                return dict(self._result)
            self._closed = True

        try:
            if not self._done_event.is_set():
                try:
                    self._ws.send("finalize")
                except Exception as exc:
                    with self._lock:
                        if self._error is None:
                            self._error = f"Cartesia STT finalize failed: {exc}"
                    self._done_event.set()
                else:
                    if not self._done_event.wait(timeout=WS_FINALIZE_TIMEOUT):
                        with self._lock:
                            if self._error is None:
                                self._error = "Cartesia STT timed out waiting for final transcript."
            try:
                self._ws.send("close")
            except Exception:
                pass
        finally:
            try:
                self._ws.close()
            except Exception:
                pass
            self._reader.join(timeout=WS_CLOSE_TIMEOUT)

        with self._lock:
            transcript = ("".join(self._final_parts) + self._interim).strip()
            if self._error:
                self._result = _err(self._error)
            else:
                self._result = _ok(transcript)
            return dict(self._result)


class CartesiaTranscriptionProvider(TranscriptionProvider):
    """Cartesia Ink STT backend supporting batch files and 16 kHz live streaming."""

    def __init__(self, services: Services) -> None:
        self._services = services

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return "Cartesia Ink"

    @property
    def streaming_capable(self) -> bool:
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
            "badge": "Live 16 kHz WebSocket + Batch",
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
        return [dict(m) for m in STT_MODELS]

    def default_model(self) -> str:
        return DEFAULT_STT_STREAM_MODEL

    def transcribe(
        self,
        file_path: str,
        *,
        model: str | None = None,
        language: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        api_key = self._api_key()
        if not api_key:
            return _err(f"{API_KEY_ENV} is not configured.")

        path = Path(file_path)
        if not path.is_file():
            return _err(f"Audio file not found: {file_path}")

        # Cartesia Batch POST /stt supports ink-whisper only.
        batch_model = DEFAULT_STT_BATCH_MODEL
        if isinstance(model, str) and model.strip() == "ink-whisper":
            batch_model = "ink-whisper"

        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        form_data: dict[str, str] = {"model": batch_model}
        lang = _base_language(language)
        if lang:
            form_data["language"] = lang

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Cartesia-Version": CARTESIA_API_VERSION,
        }
        timeout = httpx.Timeout(
            connect=HTTP_CONNECT_TIMEOUT,
            read=HTTP_READ_TIMEOUT,
            write=HTTP_WRITE_TIMEOUT,
            pool=HTTP_POOL_TIMEOUT,
        )

        try:
            with path.open("rb") as fh, httpx.Client(timeout=timeout, follow_redirects=False) as client:
                resp = client.post(
                    STT_BATCH_URL,
                    headers=headers,
                    data=form_data,
                    files={"file": (path.name, fh, mime_type)},
                )
            if resp.status_code != 200:
                detail = resp.text.strip()[:300]
                msg = f"Cartesia STT failed (HTTP {resp.status_code})"
                return _err(f"{msg}: {detail}" if detail else msg)
            payload = resp.json()
        except Exception as exc:
            return _err(f"Cartesia STT request failed: {exc}")

        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return _err("Cartesia STT returned an unexpected response payload.")
        return _ok(payload["text"].strip())

    def open_stream_session(
        self,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> TranscriptionStreamSession:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(f"{API_KEY_ENV} is not configured.")
        return CartesiaStreamSession(
            api_key,
            model=DEFAULT_STT_STREAM_MODEL,
            language=language,
        )
