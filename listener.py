"""Voice capture, VAD segmentation, speech-to-text, and wake-word detection for H.A.M.V.I.S."""

from __future__ import annotations

import asyncio
import audioop
import collections
import concurrent.futures
import io
import logging
import queue
import re
import threading
import time
import unicodedata
import wave
from collections.abc import Awaitable, Callable
from typing import Any

import discord
import httpx
import numpy as np
from discord.sinks import Sink
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps, get_vad_model

log = logging.getLogger("hamvis.listener")

_whisper_model: WhisperModel | None = None
_vad_lock = threading.Lock()
_VAD_OPTS_NORMAL = VadOptions(
    threshold=0.30,
    min_speech_duration_ms=120,
    min_silence_duration_ms=250,
    speech_pad_ms=250,
)
_VAD_OPTS_FOLLOWUP = VadOptions(
    threshold=0.25,
    min_speech_duration_ms=100,
    min_silence_duration_ms=250,
    speech_pad_ms=250,
)


def warmup_silero_vad() -> None:
    """Pre-load the local Silero neural VAD ONNX model once at startup."""
    with _vad_lock:
        get_vad_model()
    log.info("Local Silero neural VAD ready.")


def trim_with_silero_vad(mono_16k: bytes, *, in_followup: bool = False) -> bytes | None:
    """Run local neural Silero VAD (~5ms) to reject non-speech (clicks/fans/hum)
    and tightly crop dead silence around actual human speech before calling Groq.
    Returns cropped 16kHz mono PCM, or None if no human speech was detected.
    """
    if not mono_16k:
        return None
    audio_f32 = np.frombuffer(mono_16k, dtype=np.int16).astype(np.float32) / 32768.0
    opts = _VAD_OPTS_FOLLOWUP if in_followup else _VAD_OPTS_NORMAL
    try:
        with _vad_lock:
            segments = get_speech_timestamps(audio_f32, opts, sampling_rate=TARGET_SAMPLE_RATE)
    except Exception as exc:
        log.debug("Silero VAD error (%s) — passing audio through.", exc)
        return mono_16k

    if not segments:
        return None

    start_sample = max(0, int(segments[0]["start"]))
    end_sample = min(audio_f32.size, int(segments[-1]["end"]))
    if end_sample <= start_sample:
        return None
    return mono_16k[start_sample * 2 : end_sample * 2]


def get_whisper_model(model_size: str = "tiny.en") -> WhisperModel:
    """Load and cache the local faster-whisper model once."""
    global _whisper_model
    if _whisper_model is None:
        log.info("Loading local Whisper model (%s)...", model_size)
        _whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=8)
        log.info("Whisper model (%s) ready.", model_size)
    return _whisper_model


def patch_pycord_dave_decryptor() -> None:
    """Fix two bugs in py-cord 2.8.1's PacketDecryptor for DAVE + AEAD RTPSize:
    1. _decrypt_rtp_aead_xchacha20_poly1305_rtpsize hardcoded result[8:] instead of result[offset:].
    2. decrypt_rtp re-stripped the RTP extended header AFTER dave.decrypt() and dropped non-DAVE audio.
    """
    import davey
    from discord.voice.receive.reader import OPUS_SILENCE, CryptoError, PacketDecryptor

    def _fixed_aead_rtpsize(self, packet):
        packet.adjust_rtpsize()
        nonce = packet.nonce + b"\x00" * 20
        try:
            result = self.box.decrypt(
                packet.decrypted_data or packet.data,
                bytes(packet.header),
                nonce,
            )
        except Exception as exc:
            raise CryptoError(exc) from exc

        if packet.extended:
            offset = packet.update_extended_header(result)
            result = result[offset:]

        # RFC 3550 Section 5.1: strip RTP padding if the P bit is set
        # (Discord/WebRTC pads RTP payloads, which otherwise hides the DAVE 0xFAFA footer!)
        if packet.padding and result:
            pad_len = result[-1]
            if 0 < pad_len <= len(result):
                result = result[:-pad_len]

        return result

    _last_dave_err_log = 0.0

    def _fixed_decrypt_rtp(self, packet):
        nonlocal _last_dave_err_log
        state = self.client._connection
        dave = state.dave_session
        raw_payload = self._decryptor_rtp(packet)

        if dave is not None and dave.ready:
            uid = state.ssrc_user_map.get(packet.ssrc)
            if uid:
                try:
                    packet.decrypted_data = dave.decrypt(
                        uid,
                        davey.MediaType.audio,
                        raw_payload,
                    )
                except Exception as exc:
                    err_str = str(exc)
                    # If the frame is genuinely unencrypted Opus (e.g. non-DAVE / passthrough frame),
                    # pass raw_payload directly to Opus decoder instead of replacing with silence!
                    if "UnencryptedWhenPassthroughDisabled" in err_str:
                        packet.decrypted_data = raw_payload
                        now = time.monotonic()
                        if now - _last_dave_err_log > 10.0:
                            _last_dave_err_log = now
                            log.info(
                                "Unencrypted Opus passthrough for uid=%s (len=%d, tail=%s)",
                                uid,
                                len(raw_payload),
                                raw_payload[-8:].hex(),
                            )
                    else:
                        now = time.monotonic()
                        if now - _last_dave_err_log > 5.0:
                            _last_dave_err_log = now
                            log.warning(
                                "DAVE decrypt failed for uid=%s (extended=%s, len=%d, tail=%s): %s",
                                uid,
                                packet.extended,
                                len(raw_payload),
                                raw_payload[-8:].hex(),
                                exc,
                            )
                        packet.decrypted_data = OPUS_SILENCE
            else:
                # SSRC not yet mapped to a user while DAVE is active; cannot decrypt yet
                packet.decrypted_data = OPUS_SILENCE
        else:
            packet.decrypted_data = raw_payload

        return packet.decrypted_data

    PacketDecryptor._decrypt_rtp_aead_xchacha20_poly1305_rtpsize = _fixed_aead_rtpsize
    PacketDecryptor.decrypt_rtp = _fixed_decrypt_rtp

    # Fix bug #3 in py-cord 2.8.1: SocketReader._do_run calls loop.create_task() from a
    # background thread without waking up the asyncio epoll loop, causing incoming voice
    # packets to stall until the 5-second voice heartbeat fires!
    import inspect
    import select
    from discord.voice.state import SocketReader

    def _fixed_socket_reader_do_run(self):
        while not self._end.is_set():
            if not self._running.is_set():
                if not self._warned_wait:
                    self._warned_wait = True
                self._running.wait()
                continue

            if self._warned_wait:
                self._warned_wait = False

            try:
                readable, _, _ = select.select([self.state.socket], [], [], 1.0)
            except (ValueError, TypeError, OSError):
                continue

            if not readable:
                continue

            try:
                data = self.state.socket.recv(self.buffer_size)
            except OSError:
                continue

            for cb in list(self._callbacks):
                try:
                    if inspect.iscoroutinefunction(cb):
                        asyncio.run_coroutine_threadsafe(cb(data), self.state.loop)
                    else:
                        cb(data)
                except Exception:
                    log.exception("Error in socket reader callback %s", cb)

    SocketReader._do_run = _fixed_socket_reader_do_run

    # Fix bug #4 in py-cord 2.8.1: PacketRouter.run() unconditionally calls stop_recording()
    # in finally:, raising RecordingException on clean disconnect / channel moves.
    from discord.sinks.errors import RecordingException
    from discord.voice.receive.router import PacketRouter

    def _fixed_packet_router_run(self):
        try:
            self._do_run()
        except Exception as exc:
            log.debug("Error in %s loop: %s", self, exc)
            self.reader.error = exc
        finally:
            try:
                self.reader.client.stop_recording()
            except RecordingException:
                pass
            self.waiter.clear()

    PacketRouter.run = _fixed_packet_router_run
    log.info("Applied py-cord DAVE/AEAD + real-time SocketReader + PacketRouter patches.")

# Discord decoded PCM format: 48 kHz, 16-bit signed LE, stereo (2 channels)
DISCORD_SAMPLE_RATE = 48_000
DISCORD_CHANNELS = 2
DISCORD_SAMPLE_WIDTH = 2
TARGET_SAMPLE_RATE = 16_000

# Built-in wake-word patterns covering "Hey Jarvis" and "Hey Hamvis"
# plus common speech-to-text phonetic approximations of "Hamvis".
_GREETING = r"(?:hey|hi|yo|ok|okay|hello|ay|a|هاي|يا|اهلا|أهلا)"
_NAME_VARIANTS = (
    r"(?:"
    r"jarvis|jarvas|jarvus|jarves|jarlis|javis|harvis|gervis|darvis|jorvis|jorvi|garvis|charvis|dervous|dervis|dorvis|dorvus"
    r"|hamvis|ham\s*vis|hanvis|han\s*vis|hemvis|amvis|hamfis|hamphis|hamvish|hamish|hammers|havvis|havis|hamis"
    r"|جارفيس|جارفس|جرفس|همفيس|هامفيس|حامفيس|حمفيس"
    r")"
)
# Greeting-only phonetic catches for Deepgram Nova-3 ("Hey Jarvis" -> "Hey George" / "Hey Service")
# Never triggers on bare "George" or "Service" mid-sentence!
_GREET_PHONETIC_WAKE_RE = re.compile(
    rf"(?:^|\s){_GREETING}[\s,]+(?:george|service|nervous|travis)(?:\s|$|[,.:;!?،؟])",
    re.IGNORECASE,
)
# 1) Greeting + Name ("Hey Jarvis", "Hi Hamvis") matches ANYWHERE in the clip (even right after another sentence)
# 2) Bare Name ("Jarvis", "Hamvis") matches at the START of the clip so casual mentions mid-sentence don't trigger!
# 3) Name + explicit command verb ("Jarvis play ...", "Jarvis wake ...", "Jarvis pause") matches ANYWHERE!
_GREET_WAKE_REGEX = re.compile(
    rf"(?:^|\s){_GREETING}[\s,]+{_NAME_VARIANTS}(?:\s|$|[,.:;!?،؟])",
    re.IGNORECASE,
)
_BARE_START_REGEX = re.compile(
    rf"^{_NAME_VARIANTS}(?:\s|$|[,.:;!?،؟])",
    re.IGNORECASE,
)
_DIRECT_CMD_ANYWHERE_RE = re.compile(
    rf"(?:^|\s){_NAME_VARIANTS}[\s,.:;!?،؟-]+(?:play|queue|cue|shuffle|stop|pause|resume|continue|skip|next|mute|unmute|shut|kick|wake|leave|disconnect|volume|get\s+out|joke\s+mode|jokes|شغل|شغلي|وقف|كمل)\b",
    re.IGNORECASE,
)
_SERVICE_CMD_RE = re.compile(
    r"^(?:service|nervous)[\s,.:;!?-]+(?:play|queue|cue|q|shuffle|pause|resume|continue|skip|next|stop|mute|unmute|shut|kick|wake|leave|disconnect)\b",
    re.IGNORECASE,
)
_AFTER_WAKE_RE = re.compile(
    rf"(?:^|\s)(?:{_GREETING}[\s,]+)?(?:{_NAME_VARIANTS}|service|george|nervous|travis)[\s,.:;!?،؟-]*(.*)",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    """Fold Latin diacritics (e.g. 'Járvis' -> 'Jarvis') while preserving Arabic script."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFKD", text):
        if unicodedata.combining(ch) and ord(ch) < 0x0600:
            continue
        out.append(ch)
    return "".join(out)


class WakeWordDetector:
    """Checks transcripts for 'Hey Jarvis', 'Hey Hamvis', and voice commands."""

    def __init__(self, extra_phrases: list[str] | None = None) -> None:
        self.extra_phrases = [p.lower().strip() for p in (extra_phrases or []) if p.strip()]

    def parse_command(self, transcript: str) -> tuple[str, str | None]:
        """Parse a wake-word transcript into (action, argument).

        Actions: 'shuffle_playlist', 'playlist', 'play', 'skip', 'pause',
        'resume', 'stop', 'volume_up', 'volume_down', 'wake'.
        """
        normalized = _strip_accents(transcript.strip())
        match = _AFTER_WAKE_RE.search(normalized)
        if not match:
            return ("wake", None)

        rest = match.group(1).strip()
        # Strip a repeated wake word (e.g. "Hey Hamvis. Jarvis stop." -> "stop.")
        rest = re.sub(
            rf"^(?:{_GREETING}\s+)?{_NAME_VARIANTS}[\s,.:;!?،؟-]*",
            "",
            rest,
            flags=re.IGNORECASE,
        ).strip()
        rest_clean = re.sub(r"[^\w\s]", " ", rest.lower()).strip()
        rest_clean = re.sub(r"\s+", " ", rest_clean)
        if not rest_clean:
            return ("wake", None)

        if re.match(r"^(?:shuffle)\b.*playlist", rest_clean) or rest_clean == "shuffle":
            return ("shuffle_playlist", None)
        if re.match(r"^(?:play\s+)?(?:my\s+|the\s+)?playlist\b", rest_clean):
            return ("playlist", None)

        queue_match = re.match(
            r"^(?:queue|cue|q|add\s+to\s+(?:the\s+)?queue|next\s+up)[\s,.:;!?،؟-]+(.+)",
            rest,
            re.IGNORECASE,
        ) or re.match(
            r"^(?:add|put)[\s,.:;!?،؟-]+(.+?)\s+(?:to|in|on)\s+(?:the\s+)?queue$",
            rest,
            re.IGNORECASE,
        )
        if queue_match:
            song = queue_match.group(1).strip().strip(".,!?;:\"'،؟")
            if song:
                return ("queue_song", song)

        play_match = re.match(
            r"^(?:play|بلاي|شغلني|شغلي|شغل)[\s,.:;!?،؟-]+(.+)",
            rest,
            re.IGNORECASE,
        )
        if play_match:
            song = play_match.group(1).strip().strip(".,!?;:\"'،؟")
            if song.lower() in ("my playlist", "playlist", "the playlist"):
                return ("playlist", None)
            if song:
                return ("play", song)

        if re.search(
            r"\b(?:(?:turn\s+on|enable)\s+(?:joke\s+mode|jokes)|(?:joke\s+mode|jokes)\s+on|turn\s+(?:joke\s+mode|jokes)\s+on)\b",
            rest_clean,
        ):
            return ("joke_mode_on", None)
        if re.search(
            r"\b(?:(?:turn\s+off|disable|stop)\s+(?:joke\s+mode|jokes)|(?:joke\s+mode|jokes)\s+off|turn\s+(?:joke\s+mode|jokes)\s+off|no\s+more\s+jokes)\b",
            rest_clean,
        ):
            return ("joke_mode_off", None)

        if re.match(r"^(?:skip|next)\b", rest_clean):
            return ("skip", None)
        if re.match(r"^pause\b", rest_clean):
            return ("pause", None)
        if re.match(r"^(?:resume|continue|unpause|play)$", rest_clean) or re.match(
            r"^(?:resume|continue|unpause)\b", rest_clean
        ):
            return ("resume", None)
        if re.match(r"^(?:stop|quiet|shut up)\b", rest_clean):
            return ("stop", None)
        kick_match = re.match(
            r"^(?:kick|disconnect|boot|remove)\s+(.+?)(?:\s+(?:from|out of)\s+(?:the\s+)?(?:voice|channel|call|vc))?$",
            rest_clean,
        )
        if kick_match:
            target = kick_match.group(1).strip()
            # Avoid colliding with "disconnect" (with no target) or "kick yourself"
            if target and target not in ("me", "yourself", "the channel", "voice", "call", "vc"):
                return ("kick_voice", target)

        wake_member_match = re.match(r"^wake(?:\s+up)?\s+(.+?)(?:\s+up)?$", rest_clean)
        if wake_member_match:
            target = wake_member_match.group(1).strip()
            if target and target not in ("up", "me", "yourself"):
                return ("wake_member", target)

        mute_match = re.match(
            r"^(?:shut\s+(.+?)\s+up|(?:server\s+)?mute[\s,.:;!?-]+(.+?)|silence[\s,.:;!?-]+(.+?))$",
            rest_clean,
        )
        if mute_match:
            target = (mute_match.group(1) or mute_match.group(2) or mute_match.group(3) or "").strip()
            if target and target not in ("me", "yourself"):
                return ("mute_member", target)

        unmute_match = re.match(r"^(?:server\s+)?unmute\s+(.+)$", rest_clean)
        if unmute_match:
            target = unmute_match.group(1).strip()
            if target:
                return ("unmute_member", target)

        if re.search(
            r"\b(?:leave|disconnect|get out|go away|sign off|log off|dismissed|goodbye|bye)\b",
            rest_clean,
        ):
            return ("leave", None)
        if re.search(r"\b(?:volume up|louder|turn it up)\b", rest_clean):
            return ("volume_up", None)
        if re.search(r"\b(?:volume down|quieter|lower|turn it down)\b", rest_clean):
            return ("volume_down", None)

        # Plain wake / greeting phrases still trigger "Hey sir."
        if rest_clean in ("hey", "hi", "hello", "yo", "wake up", "you there", "are you there"):
            return ("wake", None)

        # Anything else with >= 4 chars (or short yes/no answers to a follow-up question) goes to Gemini!
        if len(rest_clean) >= 4 or rest_clean in ("yes", "yep", "no", "nah", "ok"):
            return ("ask", rest.strip())

        return ("wake", None)

    def matches(self, transcript: str) -> bool:
        cleaned = re.sub(r"[^\w\s]", " ", _strip_accents(transcript).lower()).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            return False

        # "Hey Jarvis" / "Hey Hamvis" triggers anywhere; bare "Jarvis" / "Hamvis" at start,
        # OR explicit transport commands ("Jarvis stop/pause/resume/skip") anywhere!
        if (
            _GREET_WAKE_REGEX.search(cleaned)
            or _GREET_PHONETIC_WAKE_RE.search(cleaned)
            or _BARE_START_REGEX.search(cleaned)
            or _DIRECT_CMD_ANYWHERE_RE.search(cleaned)
        ):
            return True

        # Catch Whisper mishearing "Jarvis <cmd>" as "Service <cmd>" at the start
        if _SERVICE_CMD_RE.search(cleaned):
            return True

        for phrase in self.extra_phrases:
            if cleaned.startswith(phrase):
                return True

        return False


def pcm48k_stereo_to_16k_mono_pcm(pcm_bytes: bytes) -> bytes:
    """Convert Discord 48kHz stereo 16-bit PCM into DC-cleaned, normalized 16kHz mono 16-bit PCM."""
    mono_48k = audioop.tomono(pcm_bytes, DISCORD_SAMPLE_WIDTH, 0.5, 0.5)
    mono_16k, _ = audioop.ratecv(
        mono_48k,
        DISCORD_SAMPLE_WIDTH,
        1,
        DISCORD_SAMPLE_RATE,
        TARGET_SAMPLE_RATE,
        None,
    )
    # Remove DC offset and gently peak-normalize for crisp speech recognition
    samples = np.frombuffer(mono_16k, dtype=np.int16).astype(np.float32)
    if samples.size > 0:
        samples -= float(np.mean(samples))
        peak = float(np.max(np.abs(samples)))
        if 120.0 < peak < 24000.0:
            gain = min(5.0, 24000.0 / peak)
            samples *= gain
        np.clip(samples, -32768.0, 32767.0, out=samples)
        mono_16k = samples.astype(np.int16).tobytes()
    return mono_16k


def pcm16k_mono_to_wav(mono_16k: bytes, pad_ms: int = 150) -> bytes:
    """Wrap 16kHz mono PCM in a WAV container with brief silence padding so Whisper never clips edges."""
    pad_bytes = b"\x00\x00" * int(TARGET_SAMPLE_RATE * pad_ms / 1000) if pad_ms > 0 else b""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(DISCORD_SAMPLE_WIDTH)
        wf.setframerate(TARGET_SAMPLE_RATE)
        if pad_bytes:
            wf.writeframes(pad_bytes)
        wf.writeframes(mono_16k)
        if pad_bytes:
            wf.writeframes(pad_bytes)
    return buf.getvalue()


def pcm16k_mono_to_float(mono_16k: bytes) -> np.ndarray:
    audio = np.frombuffer(mono_16k, dtype=np.int16).astype(np.float32) / 32768.0
    # Pad 250ms silence on both ends — Whisper clips abrupt word boundaries without silence padding
    pad = np.zeros(int(TARGET_SAMPLE_RATE * 0.25), dtype=np.float32)
    return np.concatenate([pad, audio, pad])


class _UserSpeechBuffer:
    __slots__ = (
        "pcm",
        "preroll",
        "speaking",
        "speech_start",
        "last_voice",
        "voiced_frames",
        "peak_rms",
    )

    def __init__(self) -> None:
        self.pcm = bytearray()
        self.preroll: collections.deque[bytes] = collections.deque(maxlen=15)  # 300ms pre-roll
        self.speaking = False
        self.speech_start = 0.0
        self.last_voice = 0.0
        self.voiced_frames = 0
        self.peak_rms = 0

    def reset(self) -> None:
        self.pcm.clear()
        self.preroll.clear()
        self.speaking = False
        self.speech_start = 0.0
        self.last_voice = 0.0
        self.voiced_frames = 0
        self.peak_rms = 0


_GROQ_PROMPT = (
    "Jarvis, Hamvis, Seif, Hassan, Rawan, Amgad, Norhan, Youstina, Yehya, "
    "playlist, queue, pause, resume, skip, stop, mute, kick, wake, شغل"
)
_DEEPGRAM_KEYTERMS = (
    "Hey Jarvis",
    "Hey Hamvis",
    "Jarvis",
    "Hamvis",
    "queue",
    "add to queue",
    "Seif",
    "Hassan",
    "Rawan",
    "Amgad",
    "Norhan",
    "Youstina",
    "Yehya",
)
_GROQ_HALLUCINATIONS = {
    "thank you",
    "thanks for watching",
    "thank you for watching",
    "you",
    "bye",
    "bye bye",
    "subtitles by the amara org community",
    _GROQ_PROMPT.lower(),
}


class WakeWordSink(Sink):
    """Custom Py-cord Sink that streams decoded PCM to a background VAD + STT worker.

    Includes compatibility attributes required by py-cord 2.7/2.8's PacketDecoder and
    SinkEventRouter (is_opus, walk_children, __sink_listeners__, and pre-bound vc/client).
    """

    __sink_listeners__: list[tuple[str, str]] = []

    def __init__(
        self,
        vc: discord.VoiceClient,
        loop: asyncio.AbstractEventLoop,
        on_wake: Callable[[int, str, bytes, bool], Awaitable[None]],
        is_bot_speaking: Callable[[], bool],
        *,
        owner_user_id: int | None = None,
        owner_user_ids: tuple[int, ...] | set[int] | None = None,
        priority_user_id: int | None = None,
        priority_user_ids: tuple[int, ...] | set[int] | None = None,
        whisper_model: str = "base",
        groq_api_key: str = "",
        groq_whisper_model: str = "whisper-large-v3",
        deepgram_api_key: str = "",
        deepgram_model: str = "nova-3",
        extra_wake_phrases: list[str] | None = None,
        silence_rms_threshold: int = 300,
        silence_duration_sec: float = 0.55,
        min_speech_sec: float = 0.30,
        max_speech_sec: float = 7.0,
        cooldown_sec: float = 1.2,
    ) -> None:
        super().__init__()
        self.vc = vc
        self._loop = loop
        self._on_wake = on_wake
        self._is_bot_speaking = is_bot_speaking
        self._owner_user_ids: frozenset[int] = frozenset(
            owner_user_ids if owner_user_ids is not None else ((owner_user_id,) if owner_user_id is not None else ())
        )
        self._priority_user_ids: frozenset[int] = frozenset(
            priority_user_ids
            if priority_user_ids is not None
            else ((priority_user_id,) if priority_user_id is not None else ())
        )
        self._detector = WakeWordDetector(extra_wake_phrases)
        self._silence_rms = silence_rms_threshold
        self._silence_duration = silence_duration_sec
        self._min_speech = min_speech_sec
        self._max_speech = max_speech_sec
        self._cooldown_sec = cooldown_sec

        self._queue: queue.Queue[tuple[int, bytes, float]] = queue.Queue(maxsize=2000)
        self._stop_event = threading.Event()
        self._buffers: dict[int, _UserSpeechBuffer] = {}
        self._seen_users: set[int] = set()
        self._last_trigger_time: float = 0.0
        # Hands-free follow-up window: (user_id, expires_monotonic, expecting_command)
        self._followup_user_id: int | None = None
        self._followup_until: float = 0.0
        self._followup_expecting_cmd: bool = False
        self._whisper_model_name = whisper_model
        self._groq_api_key = groq_api_key.strip()
        self._groq_model = groq_whisper_model
        self._deepgram_api_key = deepgram_api_key.strip()
        self._deepgram_model = deepgram_model
        self._dg_http = (
            httpx.Client(
                timeout=6.0,
                limits=httpx.Limits(max_keepalive_connections=6, max_connections=8),
                headers={
                    "Authorization": f"Token {self._deepgram_api_key}",
                    "Content-Type": "audio/wav",
                },
            )
            if self._deepgram_api_key
            else None
        )
        self._dg_params = [
            ("model", self._deepgram_model),
            ("language", "en"),
            ("smart_format", "true"),
            ("punctuate", "true"),
        ] + [("keyterm", term) for term in _DEEPGRAM_KEYTERMS]
        self._http = (
            httpx.Client(
                timeout=6.0,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=6),
                headers={"Authorization": f"Bearer {self._groq_api_key}"},
            )
            if self._groq_api_key
            else None
        )
        # Sliding-window Groq RPM tracker (free tier = 20 req/min) + 429 backoff
        self._groq_lock = threading.Lock()
        self._groq_req_times: collections.deque[float] = collections.deque()
        self._groq_backoff_until: float = 0.0
        # Reuse pre-warmed local Whisper model if already loaded (zero-latency fallback!)
        has_cloud_stt = self._dg_http is not None or self._http is not None
        self._whisper = _whisper_model if has_cloud_stt else get_whisper_model(whisper_model)
        self._stt_lock = threading.Lock()
        self._stt_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=4 if self._dg_http else (3 if self._http else 1),
            thread_name_prefix="hamvis-stt",
        )

        self._worker = threading.Thread(
            target=self._process_loop,
            name="hamvis-stt-worker",
            daemon=True,
        )
        self._worker.start()

    # --- py-cord 2.7/2.8 Sink protocol methods ---
    def is_opus(self) -> bool:
        return False

    def walk_children(self, *, with_self: bool = False):
        if with_self:
            yield self

    def write(self, data: Any, user: Any) -> None:
        """Called synchronously on Py-cord's voice receive thread (~50 packets/sec)."""
        if self._stop_event.is_set() or self._is_bot_speaking():
            return

        if user is None:
            return

        user_id = user.id if hasattr(user, "id") else int(user)
        if self._owner_user_ids and user_id not in self._owner_user_ids:
            return

        pcm: bytes = data.pcm if hasattr(data, "pcm") else data
        if not pcm:
            return

        if user_id not in self._seen_users:
            self._seen_users.add(user_id)
            log.info("Receiving audio stream from user %s (first packet %d bytes)", user_id, len(pcm))

        try:
            self._queue.put_nowait((user_id, pcm, time.monotonic()))
        except queue.Full:
            # Drop frame rather than stalling the voice receive thread
            pass

    def open_followup(
        self,
        user_id: int,
        duration_sec: float = 10.0,
        *,
        expecting_command: bool = False,
    ) -> None:
        """Allow user_id to speak without repeating the wake word for duration_sec seconds."""
        # Clear any stale audio/pre-roll buffered before H.A.M.V.I.S finished speaking
        buf = self._buffers.get(user_id)
        if buf is not None:
            buf.reset()
        self._followup_user_id = user_id
        self._followup_until = time.monotonic() + duration_sec
        self._followup_expecting_cmd = expecting_command
        log.info(
            "Follow-up window opened for user %s (%.0fs, expecting_command=%s)",
            user_id,
            duration_sec,
            expecting_command,
        )

    def clear_followup(self) -> None:
        self._followup_user_id = None
        self._followup_until = 0.0
        self._followup_expecting_cmd = False

    def cleanup(self) -> None:
        self.finished = True
        self._stop_event.set()
        self._stt_executor.shutdown(wait=False, cancel_futures=True)
        for client in (self._dg_http, self._http):
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    # --- Background VAD + STT worker ---
    def _process_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                user_id, pcm, now = self._queue.get(timeout=0.04)
                self._ingest_frame(user_id, pcm, now)
            except queue.Empty:
                now = time.monotonic()

            self._flush_ready_buffers(now)

    def _ingest_frame(self, user_id: int, pcm: bytes, now: float) -> None:
        buf = self._buffers.get(user_id)
        if buf is None:
            buf = self._buffers[user_id] = _UserSpeechBuffer()

        rms = audioop.rms(pcm, DISCORD_SAMPLE_WIDTH)
        if rms >= self._silence_rms:
            if not buf.speaking:
                buf.speaking = True
                buf.speech_start = now
                # Prepend 300ms pre-roll so the soft start of "Hey..." is never clipped
                for pre_frame in buf.preroll:
                    buf.pcm.extend(pre_frame)
                buf.preroll.clear()
            buf.last_voice = now
            buf.voiced_frames += 1
            if rms > buf.peak_rms:
                buf.peak_rms = rms
            buf.pcm.extend(pcm)
        elif buf.speaking:
            # Keep trailing silence while waiting for end-of-utterance
            buf.pcm.extend(pcm)
        else:
            buf.preroll.append(pcm)

    def _flush_ready_buffers(self, now: float) -> None:
        for user_id, buf in list(self._buffers.items()):
            if not buf.speaking:
                continue

            silence_elapsed = now - buf.last_voice
            speech_elapsed = now - buf.speech_start
            voiced_sec = buf.voiced_frames * 0.02  # each Opus frame is 20ms
            audio_sec = len(buf.pcm) / (DISCORD_SAMPLE_RATE * DISCORD_CHANNELS * DISCORD_SAMPLE_WIDTH)

            # Adaptive VAD: flush crisp short commands ("Jarvis", "Jarvis skip/pause") faster
            # while giving multi-word questions a slightly longer natural breath pause.
            target_silence = (
                min(self._silence_duration, 0.45)
                if voiced_sec < 1.3
                else self._silence_duration
            )

            if silence_elapsed >= target_silence or audio_sec >= self._max_speech or speech_elapsed >= self._max_speech:
                raw_pcm = bytes(buf.pcm)
                peak_rms = buf.peak_rms
                started_at = buf.speech_start
                buf.reset()

                # Check follow-up against when the user STARTED speaking, not after a 4s sentence finishes!
                in_followup = self._followup_user_id == user_id and started_at <= self._followup_until
                min_voiced = 0.18 if in_followup else min(self._min_speech, 0.24)
                # Drop tiny quiet micro-blips (clicks/breaths) so they never waste STT quota
                if (
                    voiced_sec >= min_voiced
                    and len(raw_pcm) > 0
                    and (in_followup or peak_rms >= self._silence_rms * 1.8 or voiced_sec >= 0.40)
                ):
                    self._stt_executor.submit(
                        self._handle_utterance, user_id, raw_pcm, now, started_at
                    )
                else:
                    log.debug(
                        "Discarded short noise [user=%s]: voiced=%.2fs, peak_rms=%d",
                        user_id,
                        voiced_sec,
                        peak_rms,
                    )

    def _build_initial_prompt(self) -> str:
        # Vocabulary-style prompt hints "Jarvis", "Hamvis", and friend codenames without giving
        # Whisper a full greeting sentence that it tends to hallucinate on silence.
        return _GROQ_PROMPT

    def _can_use_groq(self, user_id: int, in_followup: bool) -> bool:
        """Smart sliding-window RPM budget so background chatter never 429s the owner."""
        if self._http is None:
            return False
        now = time.monotonic()
        is_priority = in_followup or (user_id in self._priority_user_ids)
        with self._groq_lock:
            if now < self._groq_backoff_until:
                return False
            cutoff = now - 60.0
            while self._groq_req_times and self._groq_req_times[0] < cutoff:
                self._groq_req_times.popleft()
            used = len(self._groq_req_times)
            # Reserve the last 5 req/min exclusively for owner or active follow-up commands
            limit = 19 if is_priority else 14
            if used >= limit:
                return False
            self._groq_req_times.append(now)
            return True

    def _transcribe_deepgram(self, wav_bytes: bytes) -> tuple[str, float]:
        """Primary ultra-fast Deepgram Nova-3 STT (~380ms, keyterm-boosted). Returns (text, confidence)."""
        assert self._dg_http is not None
        resp = self._dg_http.post(
            "https://api.deepgram.com/v1/listen",
            params=self._dg_params,
            content=wav_bytes,
        )
        resp.raise_for_status()
        payload = resp.json()
        channels = (payload.get("results") or {}).get("channels") or []
        if not channels:
            return "", 0.0
        ch = channels[0]
        alts = ch.get("alternatives") or []
        if not alts:
            return "", 0.0
        alt = alts[0]
        text = (alt.get("transcript") or "").strip()
        conf = float(alt.get("confidence", 0.0))

        if not text or conf < 0.30:
            if text:
                log.info("Deepgram dropped low-confidence [conf=%.2f]: %r", conf, text)
            return "", 0.0

        return text, conf

    def _transcribe_groq(self, wav_bytes: bytes, prompt: str) -> tuple[str, bool]:
        """Returns (transcript, high_confidence_english).

        Auto-detects language so English and Egyptian Arabic code-switching both transcribe cleanly.
        """
        assert self._http is not None
        resp = self._http.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data={
                "model": self._groq_model,
                "prompt": prompt,
                "temperature": "0",
                "response_format": "verbose_json",
            },
        )
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("retry-after", "5") or 5.0)
            with self._groq_lock:
                self._groq_backoff_until = time.monotonic() + min(max(retry_after, 2.0), 15.0)
            resp.raise_for_status()
        resp.raise_for_status()
        payload = resp.json()
        segments = payload.get("segments") or []
        min_alp = 0.0
        max_nsp = 0.0
        if segments:
            # Only drop segments that Groq strongly flags as non-speech / hallucination
            # so quiet or short commands ("Hey Jarvis", "pause", "skip") are never lost.
            valid_texts: list[str] = []
            for s in segments:
                seg_text = (s.get("text") or "").strip()
                nsp = float(s.get("no_speech_prob", 0.0))
                alp = float(s.get("avg_logprob", 0.0))
                if nsp >= 0.80 or (nsp >= 0.65 and alp <= -1.25):
                    if seg_text:
                        log.info(
                            "Groq dropped non-speech [no_speech=%.2f, logprob=%.2f]: %r",
                            nsp,
                            alp,
                            seg_text,
                        )
                    continue
                if seg_text:
                    valid_texts.append(seg_text)
                    min_alp = min(min_alp, alp)
                    max_nsp = max(max_nsp, nsp)
            text = " ".join(valid_texts).strip()
        else:
            text = (payload.get("text") or "").strip()

        # Filter out classic Whisper silence hallucinations (never block "hamvis" or "jarvis"!)
        lowered = text.lower().strip(".,!? ")
        if lowered in _GROQ_HALLUCINATIONS or lowered.startswith("jarvis, hamvis, seif"):
            return "", False

        # Only mark high_conf=True when Groq is confident AND detected English cleanly
        detected_lang = str(payload.get("language") or "").lower()
        high_conf = bool(
            text
            and text.isascii()
            and detected_lang in ("en", "english", "")
            and max_nsp < 0.25
            and min_alp > -0.45
        )
        return text, high_conf

    def _transcribe_local(self, mono_16k: bytes, prompt: str) -> str:
        if self._whisper is None:
            self._whisper = get_whisper_model(self._whisper_model_name)
        audio_f32 = pcm16k_mono_to_float(mono_16k)
        lang = "en" if self._whisper_model_name.endswith(".en") else None
        with self._stt_lock:
            segments, _ = self._whisper.transcribe(
                audio_f32,
                language=lang,
                beam_size=1,
                best_of=1,
                vad_filter=True,
                initial_prompt=prompt,
                condition_on_previous_text=False,
                no_speech_threshold=0.75,
            )
            return " ".join(s.text.strip() for s in segments).strip()

    def _handle_utterance(
        self,
        user_id: int,
        raw_pcm: bytes,
        enqueued_at: float,
        speech_started_at: float | None = None,
    ) -> None:
        now = time.monotonic()
        # Drop stale utterances that sat in the queue > 2.5s behind background chatter
        if now - enqueued_at > 2.5:
            return

        mono_16k = pcm48k_stereo_to_16k_mono_pcm(raw_pcm)
        check_ts = speech_started_at if speech_started_at is not None else enqueued_at
        in_followup = self._followup_user_id == user_id and check_ts <= self._followup_until

        # Neural Silero VAD (~5ms): drop keyboard clicks, fans, mic bumps & crop dead silence
        # BEFORE spending any Groq API quota!
        trimmed_16k = trim_with_silero_vad(mono_16k, in_followup=in_followup)
        if trimmed_16k is None:
            log.debug("Silero VAD rejected non-speech [user=%s] (0 Groq calls)", user_id)
            return

        wav_bytes = pcm16k_mono_to_wav(trimmed_16k, pad_ms=120)
        prompt = self._build_initial_prompt()

        transcript = ""
        high_conf = False
        stt_done = False

        # 1. Primary: Deepgram Nova-3 (~380ms, keyterm-boosted, no 20 RPM limit)
        if self._dg_http is not None:
            try:
                dg_text, dg_conf = self._transcribe_deepgram(wav_bytes)
                transcript = dg_text
                high_conf = dg_conf >= 0.82
                stt_done = True
                # If Deepgram English confidence is low (likely Arabic song or mixed Egyptian Arabic)
                # AND the user addressed H.A.M.V.I.S or is in a follow-up window, refine with
                # multilingual Groq Whisper Large-v3 (~0.5s) so Arabic titles come through crystal clear!
                if (
                    dg_text
                    and dg_conf < 0.78
                    and (in_followup or self._detector.matches(dg_text))
                    and self._can_use_groq(user_id, in_followup)
                ):
                    try:
                        groq_text, _ = self._transcribe_groq(wav_bytes, prompt)
                        if groq_text:
                            log.info(
                                "Refined low-conf Deepgram (%.2f: %r) via Groq v3 -> %r",
                                dg_conf,
                                dg_text,
                                groq_text,
                            )
                            transcript = groq_text
                            high_conf = True
                    except Exception as gexc:
                        log.debug("Groq refinement skipped: %s", gexc)
            except Exception as exc:
                log.warning("Deepgram Nova-3 failed (%s) — falling back to Groq Whisper.", exc)

        # 2. Secondary: Groq Whisper Large-v3 (if Deepgram isn't configured or errored)
        if not stt_done and self._can_use_groq(user_id, in_followup):
            try:
                transcript, high_conf = self._transcribe_groq(wav_bytes, prompt)
                stt_done = True
            except Exception as exc:
                log.warning("Groq Whisper failed (%s) — falling back to local Whisper.", exc)

        # 3. Local offline fallback: pre-warmed faster-whisper (base)
        if not stt_done:
            try:
                transcript = self._transcribe_local(trimmed_16k, prompt)
            except Exception:
                log.exception("Local Whisper fallback failed")
                return

        if not transcript or len(transcript) < 2:
            return

        log.info("Heard [user=%s]: %r", user_id, transcript)

        now = time.monotonic()
        # Still honor the follow-up window if the user STARTED speaking before it expired!
        in_followup = self._followup_user_id == user_id and (
            check_ts <= self._followup_until or now <= self._followup_until
        )

        if self._detector.matches(transcript):
            if now - self._last_trigger_time < self._cooldown_sec:
                return
            self._last_trigger_time = now
            self.clear_followup()
            log.info("Wake word detected! Triggering H.A.M.V.I.S response.")
            asyncio.run_coroutine_threadsafe(
                self._on_wake(user_id, transcript, wav_bytes, high_conf), self._loop
            )
        elif in_followup:
            self._last_trigger_time = now
            was_expecting_cmd = self._followup_expecting_cmd
            self.clear_followup()
            log.info(
                "Follow-up speech from user %s (expecting_command=%s): %r -> dispatching!",
                user_id,
                was_expecting_cmd,
                transcript,
            )
            marker = f"__CMD__:{transcript}" if was_expecting_cmd else f"__FOLLOWUP__:{transcript}"
            asyncio.run_coroutine_threadsafe(
                self._on_wake(user_id, marker, wav_bytes, high_conf), self._loop
            )
