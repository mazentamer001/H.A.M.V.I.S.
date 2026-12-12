"""Configuration loader for H.A.M.V.I.S."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _parse_int_tuple(value: str | None) -> tuple[int, ...]:
    if not value or not value.strip():
        return ()
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _parse_optional_int(value: str | None) -> int | None:
    ids = _parse_int_tuple(value)
    return ids[0] if ids else None


def _parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip().lower() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Config:
    discord_token: str = field(default_factory=lambda: os.getenv("DISCORD_TOKEN", "").strip())
    owner_user_id: int | None = field(
        default_factory=lambda: _parse_optional_int(os.getenv("OWNER_USER_ID"))
    )
    owner_user_ids: tuple[int, ...] = field(
        default_factory=lambda: _parse_int_tuple(os.getenv("OWNER_USER_ID"))
    )
    listen_all_users: bool = field(
        default_factory=lambda: os.getenv("LISTEN_ALL_USERS", "false").strip().lower()
        in ("1", "true", "yes", "on")
    )
    tts_voice: str = field(
        default_factory=lambda: os.getenv("TTS_VOICE", "en-GB-RyanNeural").strip()
    )
    whisper_model: str = field(
        default_factory=lambda: os.getenv("WHISPER_MODEL", "base").strip()
    )
    wake_reply: str = field(
        default_factory=lambda: os.getenv("WAKE_REPLY", "Hey sir.").strip()
    )
    music_channel_name: str = field(
        default_factory=lambda: os.getenv("MUSIC_COMMAND_CHANNEL", "span").strip()
    )
    music_command_prefix: str = field(
        default_factory=lambda: os.getenv("MUSIC_COMMAND_PREFIX", "m!p").strip()
    )
    music_reply: str = field(
        default_factory=lambda: os.getenv("MUSIC_REPLY", "Song played successfully, sir.").strip()
    )
    spotify_playlist_url: str = field(
        default_factory=lambda: os.getenv("SPOTIFY_PLAYLIST_URL", "").strip()
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    )
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip()
    )
    groq_whisper_model: str = field(
        default_factory=lambda: os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3").strip()
    )
    deepgram_api_key: str = field(
        default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", "").strip()
    )
    deepgram_model: str = field(
        default_factory=lambda: os.getenv("DEEPGRAM_MODEL", "nova-3").strip()
    )
    extra_wake_phrases: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("EXTRA_WAKE_PHRASES"))
    )
    silence_rms_threshold: int = field(
        default_factory=lambda: int(os.getenv("SILENCE_RMS_THRESHOLD", "300"))
    )
    silence_duration_sec: float = field(
        default_factory=lambda: float(os.getenv("SILENCE_DURATION_SEC", "0.7"))
    )
    min_speech_sec: float = field(
        default_factory=lambda: float(os.getenv("MIN_SPEECH_SEC", "0.35"))
    )
    max_speech_sec: float = field(
        default_factory=lambda: float(os.getenv("MAX_SPEECH_SEC", "4.0"))
    )
    cache_dir: Path = field(default_factory=lambda: BASE_DIR / "cache")


config = Config()
