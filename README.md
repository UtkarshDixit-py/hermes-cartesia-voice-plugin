# hermes-cartesia-voice-plugin

Cartesia Sonic text-to-speech and Cartesia Ink speech-to-text providers for [Hermes Agent](https://github.com/NousResearch/hermes-agent), built on `hermes_sdk`.

## Capabilities

- **TTS (`tts.provider: cartesia`):**
  - Synthesizes speech via `POST https://api.cartesia.ai/tts/bytes` (`Cartesia-Version: 2026-08-14`), supporting `sonic-3.6`, `sonic-3.5`, `sonic-3`, and `sonic-latest`.
  - Streams raw 24 kHz mono `pcm_s16le` audio (`streams_pcm = True`, `stream_sample_rate = 24000`) for low-latency CLI/TUI/Desktop voice playback.
  - Supports MP3 and WAV file output, speed clamping (`0.6`-`1.5`), and voice-bubble delivery (`voice_compatible = True`).
- **STT (`stt.provider: cartesia`):**
  - Batch file transcription via `POST https://api.cartesia.ai/stt` (`ink-whisper`).
  - Live 16 kHz mono `pcm_s16le` WebSocket streaming via `wss://api.cartesia.ai/stt/websocket` (`ink-2`) with incremental partial transcripts and manual `finalize`.
- **CLI:**
  - `hermes cartesia voices [--query TEXT] [--language CODE] [--limit N]` lists voices from `GET https://api.cartesia.ai/voices`.

## Installation & Configuration

```bash
hermes plugins install cartesia-voice
```

Add your Cartesia API key (from https://play.cartesia.ai/keys) to your Hermes profile secrets as `CARTESIA_API_KEY`, then configure `config.yaml`:

```yaml
tts:
  provider: cartesia
  model: sonic-3.6
  voice: 6ccbfb76-1fc6-48f7-b71d-91ac6298247b

stt:
  provider: cartesia
  streaming: true
```

## Disclosure

- **Network calls & billing:** Sends text to `https://api.cartesia.ai/tts/bytes`, audio files to `https://api.cartesia.ai/stt`, live microphone PCM frames to `wss://api.cartesia.ai/stt/websocket`, and voice-list queries (only when running `hermes cartesia voices`) to `https://api.cartesia.ai/voices`. Cartesia API usage requires a Cartesia account (free tier / paid plans per Cartesia pricing).
- **Credentials:** Reads `CARTESIA_API_KEY` exclusively through Hermes profile secrets (`services.secrets.get("CARTESIA_API_KEY")`). Never reads `os.environ` or credential files directly.
- **System access:** No subprocesses, no persistent background daemons (live STT uses a per-session reader thread joined on `finalize()`), no telemetry, no self-updating code, and no writes outside the requested TTS `output_path`.
