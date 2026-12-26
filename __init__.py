"""Hermes Agent plugin for Cartesia Sonic TTS and Cartesia Ink STT."""

from __future__ import annotations

from collections.abc import Mapping

from hermes_sdk import CliArgument, CliContext, CliResult, Plugin, Services

from ._constants import API_KEY_ENV
from ._stt import CartesiaTranscriptionProvider
from ._tts import CartesiaTTSProvider, fetch_remote_voices

plugin = Plugin()


def _create_tts(services: Services) -> CartesiaTTSProvider:
    return CartesiaTTSProvider(services)


def _create_stt(services: Services) -> CartesiaTranscriptionProvider:
    return CartesiaTranscriptionProvider(services)


plugin.speech(_create_tts)
plugin.speech(_create_stt)


@plugin.cli_command(
    "cartesia",
    "Cartesia voice tools (run 'hermes cartesia voices' to browse voices).",
)
def cartesia_root(ctx: CliContext, args: Mapping[str, object]) -> CliResult:
    return CliResult("Usage: hermes cartesia voices [--query TEXT] [--language CODE] [--limit N]")


@plugin.cli_command(
    "cartesia voices",
    "List available Cartesia Sonic voices from your account.",
    arguments=(
        CliArgument("--query", help="Filter voices by name, description, or ID.", aliases=("-q",)),
        CliArgument("--language", help="Filter voices by language or locale (e.g. en, hi, fr).", aliases=("-l",)),
        CliArgument("--limit", help="Maximum voices to return (1-100).", kind=int, default=25, aliases=("-n",)),
    ),
)
def cartesia_voices(ctx: CliContext, args: Mapping[str, object]) -> CliResult:
    api_key = ctx.services.secrets.get(API_KEY_ENV)
    if not api_key or not api_key.strip():
        return CliResult(
            f"{API_KEY_ENV} is not set. Add it to your Hermes profile secrets first.",
            status=1,
        )
    query = args.get("query")
    language = args.get("language")
    limit = args.get("limit")
    try:
        voices = fetch_remote_voices(
            api_key.strip(),
            query=query if isinstance(query, str) else None,
            language=language if isinstance(language, str) else None,
            limit=limit if isinstance(limit, int) else 25,
        )
    except Exception as exc:
        return CliResult(str(exc), status=1)

    if not voices:
        return CliResult("No matching Cartesia voices found.")

    lines = []
    for voice in voices:
        vid = str(voice.get("id", "")).strip()
        vname = str(voice.get("name", "")).strip() or vid
        vlang = str(voice.get("language", "")).strip()
        vgender = str(voice.get("gender", "")).strip()
        meta = ", ".join(part for part in (vlang, vgender) if part)
        suffix = f" ({meta})" if meta else ""
        lines.append(f"{vid}  {vname}{suffix}")
    return CliResult("\n".join(lines))
