"""Text-to-Speech engine for H.A.M.V.I.S using Microsoft Edge Neural TTS with live streaming."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
from collections.abc import Iterable
from pathlib import Path

import discord
import edge_tts

log = logging.getLogger("hamvis.tts")


class TTSEngine:
    """Synthesizes neural speech with edge-tts, caches common clips, and streams dynamic replies."""

    def __init__(self, voice: str, cache_dir: Path) -> None:
        self.voice = voice
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._speak_lock = asyncio.Lock()
        self.is_speaking: bool = False

    def _cache_path(self, text: str) -> Path:
        digest = hashlib.sha256(f"{self.voice}:{text}".encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"tts_{digest}.mp3"

    async def synthesize(self, text: str) -> Path:
        """Generate (or reuse cached) MP3 file for the given text."""
        out_path = self._cache_path(text)
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path

        log.info("Synthesizing TTS (%s): %r", self.voice, text)
        tmp_path = out_path.with_suffix(".mp3.tmp")
        communicate = edge_tts.Communicate(text=text, voice=self.voice)
        await communicate.save(str(tmp_path))
        tmp_path.replace(out_path)
        return out_path

    async def precache_all(self, phrases: Iterable[str]) -> None:
        """Pre-synthesize all common phrases concurrently so they play with 0ms delay."""
        unique = list(dict.fromkeys(p for p in phrases if p))

        async def _one(phrase: str) -> None:
            try:
                await self.synthesize(phrase)
            except Exception:
                log.exception("Failed to pre-cache TTS reply %r", phrase)

        await asyncio.gather(*(_one(p) for p in unique))
        log.info("Pre-cached %d common TTS replies (%s).", len(unique), self.voice)

    async def speak(self, vc: discord.VoiceClient, text: str) -> None:
        """Speak text into the connected Discord VoiceClient.

        Uses instant local cache if pre-cached; otherwise streams edge-tts MP3 chunks
        directly into ffmpeg stdin so speech starts on the very first audio chunk.
        """
        if not vc or not vc.is_connected() or not text or not text.strip():
            return

        async with self._speak_lock:
            if not vc.is_connected():
                return

            done = asyncio.Event()
            loop = asyncio.get_running_loop()

            def _after_play(error: Exception | None) -> None:
                if error:
                    log.error("Audio playback error: %s", error)
                loop.call_soon_threadsafe(done.set)

            self.is_speaking = True
            pipe_r_file = None
            stream_task: asyncio.Task | None = None
            try:
                if vc.is_playing() or vc.is_paused():
                    player = getattr(vc, "_player", None)
                    if player is not None:
                        vc._player = None
                        player.stop()
                        if player is not threading.current_thread() and player.is_alive():
                            await asyncio.to_thread(player.join, 1.0)

                cached = self._cache_path(text)
                if cached.exists() and cached.stat().st_size > 0:
                    source = discord.FFmpegPCMAudio(
                        str(cached),
                        before_options="-nostdin -loglevel error",
                    )
                    vc.play(source, after=_after_play)
                    await asyncio.wait_for(done.wait(), timeout=25.0)
                else:
                    # Live-stream edge-tts MP3 chunks into ffmpeg via OS pipe
                    r_fd, w_fd = os.pipe()
                    pipe_r_file = os.fdopen(r_fd, "rb", buffering=0)
                    pipe_w_file = os.fdopen(w_fd, "wb", buffering=0)

                    async def _feed_pipe() -> None:
                        try:
                            communicate = edge_tts.Communicate(text=text, voice=self.voice)
                            async for chunk in communicate.stream():
                                if chunk["type"] == "audio":
                                    await asyncio.to_thread(pipe_w_file.write, chunk["data"])
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            log.exception("Error streaming edge-tts audio")
                        finally:
                            try:
                                pipe_w_file.close()
                            except OSError:
                                pass

                    stream_task = asyncio.create_task(_feed_pipe())
                    source = discord.FFmpegPCMAudio(
                        pipe_r_file,
                        pipe=True,
                        before_options="-loglevel error",
                    )
                    vc.play(source, after=_after_play)
                    await asyncio.wait_for(done.wait(), timeout=30.0)
            except asyncio.TimeoutError:
                log.warning("TTS playback timed out for %r — resetting speaking lock.", text[:40])
            finally:
                if stream_task and not stream_task.done():
                    stream_task.cancel()
                if pipe_r_file is not None:
                    try:
                        pipe_r_file.close()
                    except OSError:
                        pass
                # Brief tail guard so trailing speaker-bleed echo isn't re-captured
                await asyncio.sleep(0.12)
                self.is_speaking = False
