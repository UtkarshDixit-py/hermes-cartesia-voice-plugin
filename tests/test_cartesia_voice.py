"""Unit and mocked streaming tests for hermes-cartesia-voice-plugin."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin_module():
    pkg_name = "cartesia_voice_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


pkg = _load_plugin_module()
tts_mod = sys.modules["cartesia_voice_pkg._tts"]
stt_mod = sys.modules["cartesia_voice_pkg._stt"]
const_mod = sys.modules["cartesia_voice_pkg._constants"]


class _FakeSecrets:
    def __init__(self, values: dict[str, str] | None = None) -> None:
        self._values = dict(values or {})

    def get(self, name: str) -> str | None:
        return self._values.get(name)


class _FakeServices:
    def __init__(self, api_key: str | None = "sk_car_test_123") -> None:
        self.secrets = _FakeSecrets({"CARTESIA_API_KEY": api_key} if api_key is not None else {})


class _FakeStreamResponse:
    def __init__(self, status_code: int, chunks: list[bytes], body: bytes = b"") -> None:
        self.status_code = status_code
        self._chunks = chunks
        self._body = body

    def __enter__(self) -> "_FakeStreamResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def iter_bytes(self, chunk_size: int = 8192):
        for chunk in self._chunks:
            yield chunk

    def read(self) -> bytes:
        return self._body


class _FakePostResponse:
    def __init__(self, status_code: int, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> Any:
        return self._payload


def test_plugin_declarations_and_speech_factories() -> None:
    assert len(pkg.plugin.speech_factories) == 2
    assert pkg.plugin.declarations() == {
        "provides_tools": [],
        "provides_middleware": [],
        "provides_hooks": [],
    }
    services = _FakeServices()
    providers = [factory(services) for factory in pkg.plugin.speech_factories]
    tts, stt = providers[0], providers[1]
    assert tts.name == "cartesia"
    assert tts.streams_pcm is True
    assert tts.stream_sample_rate == 24000
    assert tts.voice_compatible is True
    assert tts.is_available() is True
    assert stt.name == "cartesia"
    assert stt.streaming_capable is True
    assert stt.is_available() is True


def test_providers_unavailable_without_secret() -> None:
    services = _FakeServices(api_key=None)
    tts = tts_mod.CartesiaTTSProvider(services)
    stt = stt_mod.CartesiaTranscriptionProvider(services)
    assert tts.is_available() is False
    assert stt.is_available() is False


def test_tts_synthesize_mp3_and_speed_clamping(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class _FakeClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            captured["method"] = method
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _FakeStreamResponse(200, [b"ID3", b"audio-bytes"])

        def close(self) -> None:
            self.is_closed = True

    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _FakeClient()
    out = tmp_path / "reply.mp3"
    written = tts.synthesize("Hello world", str(out), speed=2.5, format="mp3")

    assert written == str(out)
    assert out.read_bytes() == b"ID3audio-bytes"
    assert captured["url"] == const_mod.TTS_BYTES_URL
    assert captured["headers"]["Cartesia-Version"] == "2026-08-14"
    assert captured["headers"]["Authorization"] == "Bearer sk_car_test_123"
    assert captured["json"]["model_id"] == "sonic-3.6"
    assert captured["json"]["generation_config"]["speed"] == 1.5
    assert captured["json"]["output_format"]["container"] == "mp3"


def test_tts_synthesize_unsupported_format_falls_back_to_mp3(tmp_path: Path) -> None:
    class _FakeClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            return _FakeStreamResponse(200, [b"mp3data"])

        def close(self) -> None:
            self.is_closed = True

    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _FakeClient()
    out = tmp_path / "reply.ogg"
    written = tts.synthesize("Hello", str(out), format="ogg")
    assert written.endswith(".mp3")
    assert Path(written).read_bytes() == b"mp3data"


def test_tts_synthesize_http_error_cleans_up(tmp_path: Path) -> None:
    class _FakeClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            return _FakeStreamResponse(401, [], body=b"invalid api key")

    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _FakeClient()
    out = tmp_path / "fail.mp3"
    with pytest.raises(RuntimeError, match="HTTP 401"):
        tts.synthesize("Hello", str(out))
    assert not out.exists()


def test_tts_stream_pcm_frame_alignment_and_thread_safety() -> None:
    class _FakeClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            assert json["output_format"] == {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": 24000,
            }
            return _FakeStreamResponse(200, [b"\x01\x02\x03", b"\x04\x05\x06"])

    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _FakeClient()

    def _run(i: int) -> bytes:
        chunks = list(tts.stream(f"Sentence {i}", format="pcm"))
        for c in chunks:
            assert len(c) % 2 == 0
        return b"".join(chunks)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, range(4)))
    assert all(r == b"\x01\x02\x03\x04\x05\x06" for r in results)


def test_stt_batch_transcribe_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF....WAVE")
    captured: dict[str, Any] = {}

    class _FakeHttpxClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeHttpxClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], data: dict[str, str], files: dict[str, Any]):
            captured["url"] = url
            captured["headers"] = headers
            captured["data"] = data
            return _FakePostResponse(200, {"text": "  hello from cartesia  "})

    monkeypatch.setattr(stt_mod.httpx, "Client", _FakeHttpxClient)
    stt = stt_mod.CartesiaTranscriptionProvider(_FakeServices())
    res = stt.transcribe(str(audio), model="ink-2", language="en-US")

    assert res == {
        "success": True,
        "transcript": "hello from cartesia",
        "provider": "cartesia",
    }
    assert captured["url"] == const_mod.STT_BATCH_URL
    assert captured["data"] == {"model": "ink-whisper", "language": "en"}


def test_stt_batch_never_raises_on_missing_file_or_http_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stt = stt_mod.CartesiaTranscriptionProvider(_FakeServices())
    missing = stt.transcribe(str(tmp_path / "nope.wav"))
    assert missing["success"] is False
    assert missing["transcript"] == ""
    assert "not found" in missing["error"]

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")

    class _ErrClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_ErrClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, *args: Any, **kwargs: Any):
            return _FakePostResponse(503, text="service unavailable")

    monkeypatch.setattr(stt_mod.httpx, "Client", _ErrClient)
    res = stt.transcribe(str(audio))
    assert res["success"] is False
    assert "503" in res["error"]


def test_stt_ws_url_language_rules() -> None:
    url_ink2 = stt_mod._build_ws_url("ink-2", "en-US")
    assert "model=ink-2" in url_ink2
    assert "language" not in url_ink2

    url_preview = stt_mod._build_ws_url("ink-preview", "hi-IN")
    assert "language_hint=hi" in url_preview

    url_whisper = stt_mod._build_ws_url("ink-whisper", "fr-FR")
    assert "language=fr" in url_whisper


def test_stt_live_stream_session_deltas_and_finalize(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[Any] = []
    finalize_seen = threading.Event()

    class _FakeWS:
        def __init__(self) -> None:
            self._closed = False

        def send(self, payload: Any) -> None:
            sent.append(payload)
            if payload == "finalize":
                finalize_seen.set()

        def close(self) -> None:
            self._closed = True

        def __iter__(self):
            yield json.dumps({"type": "transcript", "is_final": False, "text": "Hel"})
            yield json.dumps({"type": "transcript", "is_final": True, "text": "Hello"})
            finalize_seen.wait(timeout=2.0)
            yield json.dumps({"type": "transcript", "is_final": True, "text": " world."})
            yield json.dumps({"type": "flush_done", "request_id": "req_1"})
            yield json.dumps({"type": "done", "request_id": "req_1"})

    monkeypatch.setattr(stt_mod, "ws_connect", lambda *a, **kw: _FakeWS())
    stt = stt_mod.CartesiaTranscriptionProvider(_FakeServices())
    session = stt.open_stream_session(language="en")
    session.push_audio(b"\x00\x01" * 160)
    time.sleep(0.05)
    assert session.partial_transcript() == "Hello"
    result = session.finalize()
    assert result == {
        "success": True,
        "transcript": "Hello world.",
        "provider": "cartesia",
    }
    assert "finalize" in sent
    assert "close" in sent
    assert session.finalize() == result


def test_cli_voices_command(monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_sdk import CliContext

    monkeypatch.setattr(
        pkg,
        "fetch_remote_voices",
        lambda api_key, **kw: [
            {"id": "v1", "name": "Tessa", "language": "en", "gender": "feminine"},
        ],
    )
    ctx = CliContext(plugin_id="cartesia-voice", services=_FakeServices())
    res = pkg.cartesia_voices(ctx, {"query": "Tessa", "language": "en", "limit": 10})
    assert res.status == 0
    assert "v1  Tessa (en, feminine)" in res.text

    no_key_ctx = CliContext(plugin_id="cartesia-voice", services=_FakeServices(api_key=None))
    err_res = pkg.cartesia_voices(no_key_ctx, {})
    assert err_res.status == 1


def test_tts_synthesize_wav_and_low_speed_clamping(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class _FakeClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            captured["json"] = json
            return _FakeStreamResponse(200, [b"RIFFwav"])

        def close(self) -> None:
            self.is_closed = True

    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _FakeClient()
    out = tmp_path / "reply.wav"
    written = tts.synthesize("Testing wav", str(out), speed=0.1, format="wav", language="en")
    assert written == str(out)
    assert captured["json"]["output_format"] == {
        "container": "wav",
        "encoding": "pcm_s16le",
        "sample_rate": 24000,
    }
    assert captured["json"]["generation_config"]["speed"] == 0.6
    assert captured["json"]["language"] == "en"


def test_tts_interrupted_cleans_up_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            return _FakeStreamResponse(200, [b"part1", b"part2"])

    monkeypatch.setattr(tts_mod, "interrupted", lambda: True)
    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _FakeClient()
    out = tmp_path / "partial.mp3"
    with pytest.raises(RuntimeError, match="interrupted"):
        tts.synthesize("Hello", str(out))
    assert not out.exists()


def test_tts_warm_and_release_lifecycle() -> None:
    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts.warm()
    assert tts._client is not None
    assert tts._client.is_closed is False
    tts.release()
    assert tts._client is None


def test_stt_live_stream_server_error_returns_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ErrWS:
        def send(self, payload: Any) -> None:
            pass

        def close(self) -> None:
            pass

        def __iter__(self):
            yield json.dumps({"type": "error", "message": "quota exceeded"})

    monkeypatch.setattr(stt_mod, "ws_connect", lambda *a, **kw: _ErrWS())
    stt = stt_mod.CartesiaTranscriptionProvider(_FakeServices())
    session = stt.open_stream_session()
    time.sleep(0.05)
    res = session.finalize()
    assert res == {
        "success": False,
        "transcript": "",
        "provider": "cartesia",
        "error": "quota exceeded",
    }


def test_tts_existing_alternate_suffix_survives_rejected_request(tmp_path: Path) -> None:
    existing_mp3 = tmp_path / "reply.mp3"
    sentinel = b"pre-existing-user-mp3-data"
    existing_mp3.write_bytes(sentinel)

    class _RejectClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            return _FakeStreamResponse(400, [], body=b"bad request")

    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _RejectClient()
    with pytest.raises(RuntimeError, match="HTTP 400"):
        tts.synthesize("Hello", str(tmp_path / "reply.ogg"), format="ogg")

    assert existing_mp3.read_bytes() == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reply.mp3"]


def test_tts_existing_alternate_suffix_survives_interrupted_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing_mp3 = tmp_path / "reply.mp3"
    sentinel = b"pre-existing-user-mp3-data"
    existing_mp3.write_bytes(sentinel)

    calls = 0

    def _interrupt_on_second_chunk() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    class _MidStreamClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            return _FakeStreamResponse(200, [b"chunk1", b"chunk2"])

    monkeypatch.setattr(tts_mod, "interrupted", _interrupt_on_second_chunk)
    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _MidStreamClient()
    with pytest.raises(RuntimeError, match="interrupted"):
        tts.synthesize("Hello", str(tmp_path / "reply.ogg"), format="ogg")

    assert existing_mp3.read_bytes() == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reply.mp3"]


def test_tts_existing_alternate_suffix_success_returns_fresh_path_without_clobbering(
    tmp_path: Path,
) -> None:
    existing_mp3 = tmp_path / "reply.mp3"
    sentinel = b"pre-existing-user-mp3-data"
    existing_mp3.write_bytes(sentinel)

    class _OkClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            return _FakeStreamResponse(200, [b"fresh-mp3-audio"])

    tts = tts_mod.CartesiaTTSProvider(_FakeServices())
    tts._client = _OkClient()
    written = tts.synthesize("Hello", str(tmp_path / "reply.ogg"), format="ogg")
    written_path = Path(written)

    assert written_path != existing_mp3
    assert written_path.suffix == ".mp3"
    assert written_path.parent == tmp_path
    assert written_path.read_bytes() == b"fresh-mp3-audio"
    assert existing_mp3.read_bytes() == sentinel
    # No hidden staging temp files left behind.
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted(["reply.mp3", written_path.name])
    assert not any(name.startswith(".") for name in names)
