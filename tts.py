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
        self.is_interruptible: bool = False
        self._interrupted: bool = False
        self._active_done: asyncio.Event | None = None
        self._active_stream_task: asyncio.Task | None = None
        self._active_vc: discord.VoiceClient | None = None

    @property
    def should_mute_listener(self) -> bool:
        """Mute inbound mic during normal replies, but keep listening during interruptible jokes."""
        return self.is_speaking and not self.is_interruptible

    def interrupt(self, vc: discord.VoiceClient | None = None) -> bool:
        """Immediately stop an interruptible speech (e.g. an idle joke) without stopping listening."""
        if not self.is_speaking or not self.is_interruptible:
            return False
        self._interrupted = True
        self.is_interruptible = False
        if self._active_stream_task and not self._active_stream_task.done():
            self._active_stream_task.cancel()
        target_vc = vc or self._active_vc
        if target_vc is not None:
            player = getattr(target_vc, "_player", None)
            if player is not None:
                target_vc._player = None
                player.stop()
        if self._active_done is not None:
            self._active_done.set()
        log.info("Interrupted active TTS playback cleanly.")
        return True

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

    async def speak(
        self,
        vc: discord.VoiceClient,
        text: str,
        *,
        interruptible: bool = False,
    ) -> bool:
        """Speak text into the connected Discord VoiceClient.

        Uses instant local cache if pre-cached; otherwise streams edge-tts MP3 chunks
        directly into ffmpeg stdin so speech starts on the very first audio chunk.
        Returns True if finished normally, False if interrupted or skipped.
        """
        if not vc or not vc.is_connected() or not text or not text.strip():
            return False

        async with self._speak_lock:
            if not vc.is_connected():
                return False

            done = asyncio.Event()
            loop = asyncio.get_running_loop()

            def _after_play(error: Exception | None) -> None:
                if error:
                    log.error("Audio playback error: %s", error)
                loop.call_soon_threadsafe(done.set)

            self.is_speaking = True
            self.is_interruptible = interruptible
            self._interrupted = False
            self._active_done = done
            self._active_vc = vc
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
                                if self._interrupted:
                                    break
                                if chunk["type"] == "audio":
                                    await asyncio.to_thread(pipe_w_file.write, chunk["data"])
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            if not self._interrupted:
                                log.exception("Error streaming edge-tts audio")
                        finally:
                            try:
                                pipe_w_file.close()
                            except OSError:
                                pass

                    stream_task = asyncio.create_task(_feed_pipe())
                    self._active_stream_task = stream_task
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
                was_interrupted = self._interrupted
                if stream_task and not stream_task.done():
                    stream_task.cancel()
                if pipe_r_file is not None:
                    try:
                        pipe_r_file.close()
                    except OSError:
                        pass
                # Ensure old AudioPlayer thread has fully exited before releasing lock (prevents libopus SIGABRT)
                if was_interrupted:
                    player = getattr(vc, "_player", None)
                    if player is not None and player is not threading.current_thread() and player.is_alive():
                        await asyncio.to_thread(player.join, 1.0)
                self._active_done = None
                self._active_stream_task = None
                self._active_vc = None
                self.is_interruptible = False
                # Brief tail guard for normal speech; skip delay when interrupted so reply is instant
                if not was_interrupted:
                    await asyncio.sleep(0.12)
                self.is_speaking = False
            return not was_interrupted
