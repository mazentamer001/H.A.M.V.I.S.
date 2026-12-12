"""Built-in music player for H.A.M.V.I.S using warm yt-dlp + Spotify embed resolver."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import aiohttp
import discord
import yt_dlp
from ytmusicapi import YTMusic

log = logging.getLogger("hamvis.music")

_SPOTIFY_URL_RE = re.compile(
    r"https?://open\.spotify\.com/(?:intl-[a-z]+/)?(playlist|track|album)/([A-Za-z0-9]+)"
)
_NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>'
)


class _SilentYdlLogger:
    """Suppress noisy yt-dlp stderr deprecation / extraction warnings."""

    def debug(self, msg: str) -> None:
        pass

    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        log.debug("yt-dlp error: %s", msg)


_YDL_LOGGER = _SilentYdlLogger()

_YDL_SEARCH_OPTS = {
    "extract_flat": True,
    "quiet": True,
    "no_warnings": True,
    "logger": _YDL_LOGGER,
    "source_address": "0.0.0.0",
}

_YDL_STREAM_OPTS = {
    "format": "bestaudio[acodec=opus]/bestaudio/best",
    "noplaylist": True,
    "quiet": True,
    "no_warnings": True,
    "logger": _YDL_LOGGER,
    "source_address": "0.0.0.0",
}

# Persistent YoutubeDL & YTMusic instances keep connections & JS player warm (~2.5-3x faster!)
_search_ydl_lock = threading.Lock()
_stream_ydl_lock = threading.Lock()
_ytm_lock = threading.Lock()
_search_ydl: yt_dlp.YoutubeDL | None = None
_stream_ydl: yt_dlp.YoutubeDL | None = None
_ytm_client: YTMusic | None = None


def _get_ytm() -> YTMusic:
    global _ytm_client
    if _ytm_client is None:
        _ytm_client = YTMusic()
    return _ytm_client


def _get_search_ydl() -> yt_dlp.YoutubeDL:
    global _search_ydl
    if _search_ydl is None:
        _search_ydl = yt_dlp.YoutubeDL(_YDL_SEARCH_OPTS)
    return _search_ydl


def _get_stream_ydl() -> yt_dlp.YoutubeDL:
    global _stream_ydl
    if _stream_ydl is None:
        _stream_ydl = yt_dlp.YoutubeDL(_YDL_STREAM_OPTS)
    return _stream_ydl


_FFMPEG_BEFORE_OPTS = "-nostdin -loglevel error -reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5"
_FFMPEG_OPTS = "-vn"

_PENALTY_KEYWORDS = (
    "cover",
    "slowed",
    "reverb",
    "nightcore",
    "karaoke",
    "instrumental",
    "8d audio",
    "1 hour",
    "10 hours",
    "reaction",
    "tutorial",
    "piano version",
    "acoustic cover",
    "remix",
)

# LRU cache of resolved TrackInfo objects (YouTube stream URLs stay valid ~6h; cache for 2h)
_TRACK_CACHE_TTL_SEC = 7200.0
_TRACK_CACHE_MAX = 200
_track_cache_lock = threading.Lock()
_track_cache: OrderedDict[str, tuple[float, TrackInfo]] = OrderedDict()

# Cache resolved Spotify playlists/albums for 10 minutes
_SPOTIFY_CACHE_TTL_SEC = 600.0
_spotify_cache: dict[str, tuple[float, str | None, list[str]]] = {}


@dataclass(frozen=True)
class TrackInfo:
    stream_url: str
    title: str
    webpage_url: str | None = None
    thumbnail: str | None = None
    duration: int | None = None
    uploader: str | None = None
    source_query: str = ""


def _cache_key(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower())


def _get_cached_track(query: str) -> TrackInfo | None:
    key = _cache_key(query)
    now = time.monotonic()
    with _track_cache_lock:
        entry = _track_cache.get(key)
        if not entry:
            return None
        ts, track = entry
        if now - ts > _TRACK_CACHE_TTL_SEC:
            _track_cache.pop(key, None)
            return None
        _track_cache.move_to_end(key)
        return track


def _put_cached_track(query: str, track: TrackInfo) -> None:
    key = _cache_key(query)
    with _track_cache_lock:
        _track_cache[key] = (time.monotonic(), track)
        _track_cache.move_to_end(key)
        while len(_track_cache) > _TRACK_CACHE_MAX:
            _track_cache.popitem(last=False)


def _invalidate_cached_track(query: str) -> None:
    if not query:
        return
    with _track_cache_lock:
        _track_cache.pop(_cache_key(query), None)


def stop_audio_only(vc: discord.VoiceClient) -> None:
    """Stop outbound audio playback without stopping py-cord's inbound AudioReader.

    Waits briefly for the old AudioPlayer thread to exit so two threads never
    call libopus opus_encode() concurrently on the same encoder instance.
    """
    player = getattr(vc, "_player", None)
    if player is not None:
        vc._player = None
        player.stop()
        if player is not threading.current_thread() and player.is_alive():
            player.join(timeout=1.0)
    if getattr(vc, "_player_future", None):
        vc.loop.call_soon_threadsafe(
            vc._set_future_result_if_pending, vc._player_future, None
        )
        vc._player_future = None


async def resolve_spotify_url(
    url: str, *, use_cache: bool = True
) -> tuple[str | None, list[str]]:
    """Resolve a public Spotify playlist, album, or track URL into (name, [search_queries])."""
    match = _SPOTIFY_URL_RE.search(url)
    if not match:
        return None, []

    kind, spotify_id = match.group(1), match.group(2)
    cache_key = f"{kind}:{spotify_id}"
    if use_cache:
        cached = _spotify_cache.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _SPOTIFY_CACHE_TTL_SEC:
            return cached[1], list(cached[2])

    embed_url = f"https://open.spotify.com/embed/{kind}/{spotify_id}"
    headers = {"User-Agent": "Mozilla/5.0"}
    async with aiohttp.ClientSession(headers=headers) as session:
        async with session.get(embed_url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            resp.raise_for_status()
            html = await resp.text()

    data_match = _NEXT_DATA_RE.search(html)
    if not data_match:
        raise ValueError("Could not parse Spotify embed data.")

    data = json.loads(data_match.group(1))
    entity = data["props"]["pageProps"]["state"]["data"]["entity"]
    name = (entity.get("name") or entity.get("title") or "").strip() or None

    queries: list[str] = []
    if kind in ("playlist", "album"):
        for item in entity.get("trackList", []):
            title = (item.get("title") or "").strip()
            artist = (item.get("subtitle") or "").replace("\xa0", " ").strip()
            if title:
                queries.append(f"{title} - {artist}" if artist else title)
    elif kind == "track":
        artists = ", ".join(
            a.get("name", "").strip() for a in entity.get("artists", []) if a.get("name")
        )
        if name:
            queries.append(f"{name} - {artists}" if artists else name)

    _spotify_cache[cache_key] = (time.monotonic(), name, list(queries))
    log.info("Resolved Spotify %s %r (%d tracks)", kind, name, len(queries))
    return name, queries


_YTM_PENALTY_KEYWORDS = (
    "live",
    "acoustic",
    "remix",
    "slowed",
    "reverb",
    "sped up",
    "karaoke",
    "instrumental",
    "cover",
    "jazz edition",
)


def _search_ytmusic_urls(query: str) -> list[tuple[str, str | None, str | None]]:
    """Fast YouTube Music catalog search returning [(watch_url, pretty_title, artist_str), ...]."""
    try:
        with _ytm_lock:
            results = _get_ytm().search(query, filter="songs", limit=5)
    except Exception as exc:
        log.debug("YTMusic search failed for %r (%s) — falling back to ytsearch.", query, exc)
        return []

    if not results:
        return []

    q_lower = query.lower()
    scored: list[tuple[float, int, str, str | None, str | None]] = []
    for idx, item in enumerate(results):
        vid = item.get("videoId")
        if not vid:
            continue
        title = (item.get("title") or "").strip()
        artists = ", ".join(
            a.get("name", "").strip() for a in (item.get("artists") or []) if a.get("name")
        )
        t_low = title.lower()
        score = 0.0
        for kw in _YTM_PENALTY_KEYWORDS:
            if kw in t_low and kw not in q_lower:
                score -= 4.0
        pretty = f"{artists} - {title}" if (artists and title) else (title or None)
        scored.append((score, -idx, f"https://www.youtube.com/watch?v={vid}", pretty, artists or None))

    scored.sort(reverse=True)
    return [(url, pretty, artist) for _, _, url, pretty, artist in scored]


def _score_candidate(entry: dict, query_lower: str) -> float:
    """Rank YouTube search candidates by title/query overlap + official studio preference."""
    title = (entry.get("title") or "").lower()
    uploader = (entry.get("uploader") or entry.get("channel") or "").lower()
    duration = entry.get("duration") or 0

    score = 0.0
    # Word-overlap relevance: prevent a random popular video by the same artist from beating the requested track!
    q_words = [w for w in re.findall(r"\w+", query_lower) if len(w) >= 2]
    if q_words:
        haystack = f"{title} {uploader}"
        matched = sum(1 for w in q_words if w in haystack)
        score += (matched / len(q_words)) * 7.0

    if uploader.endswith(" - topic"):
        score += 4.5
    if "vevo" in uploader:
        score += 2.5
    if "official audio" in title:
        score += 3.5
    elif "official music video" in title or "official video" in title:
        score += 2.0
    elif "lyrics" in title or "كلمات" in title:
        score += 1.0

    for kw in _PENALTY_KEYWORDS:
        if kw in title and kw not in query_lower:
            score -= 6.0

    if duration:
        if duration < 45:
            score -= 5.0
        elif duration > 720:
            score -= 4.0
        elif 90 <= duration <= 420:
            score += 1.0

    return score


def _extract_stream_sync(query: str, *, bypass_cache: bool = False) -> TrackInfo:
    """Blocking smart YTMusic -> yt-dlp search + warm extraction; run via asyncio.to_thread."""
    if not bypass_cache:
        cached = _get_cached_track(query)
        if cached is not None:
            log.info("Track cache hit (0ms): %s", cached.title)
            return cached

    ytm_meta: dict[str, tuple[str | None, str | None]] = {}
    if query.startswith(("http://", "https://")):
        urls_to_try = [query]
    else:
        base_q = re.sub(r"[.,!?;:\"'،؟]+", " ", query)
        base_q = re.sub(r"\s+", " ", base_q).strip()

        # 1. Try YouTube Music official studio song catalog first (~0.5s, super accurate!)
        ytm_hits = _search_ytmusic_urls(base_q)
        if ytm_hits:
            urls_to_try = []
            for url, pretty, artist in ytm_hits:
                urls_to_try.append(url)
                ytm_meta[url] = (pretty, artist)
        else:
            # 2. Fallback to general YouTube search with relevance + official-audio ranking
            candidates_to_try = [base_q]
            cleaned_no_by = re.sub(r"\bby\b", " ", base_q, flags=re.IGNORECASE)
            cleaned_no_by = re.sub(r"\s+", " ", cleaned_no_by).strip()
            if cleaned_no_by and cleaned_no_by not in candidates_to_try:
                candidates_to_try.append(cleaned_no_by)
            title_only = re.split(r"\bby\b", base_q, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if title_only and title_only not in candidates_to_try:
                candidates_to_try.append(title_only)

            entries: list[dict] = []
            used_query = base_q
            with _search_ydl_lock:
                ydl = _get_search_ydl()
                for q_try in candidates_to_try:
                    search_res = ydl.extract_info(f"ytsearch5:{q_try}", download=False)
                    entries = [
                        e
                        for e in (search_res or {}).get("entries", [])
                        if e and (e.get("id") or e.get("url"))
                    ]
                    if entries:
                        used_query = q_try
                        break

            if not entries:
                raise ValueError(f"No results found for {query!r}")

            query_lower = used_query.lower()
            ranked = [
                entry
                for _, entry in sorted(
                    enumerate(entries),
                    key=lambda pair: (_score_candidate(pair[1], query_lower), -pair[0]),
                    reverse=True,
                )
            ]
            urls_to_try = [
                (
                    e.get("url")
                    if (e.get("url") or "").startswith("http")
                    else f"https://www.youtube.com/watch?v={e['id']}"
                )
                for e in ranked
            ]

    last_err: Exception | None = None
    with _stream_ydl_lock:
        ydl = _get_stream_ydl()
        for candidate_url in urls_to_try:
            try:
                info = ydl.extract_info(candidate_url, download=False)
                if not info:
                    continue
                if "entries" in info:
                    valid = [e for e in info["entries"] if e]
                    if not valid:
                        continue
                    info = valid[0]

                pretty_title, pretty_artist = ytm_meta.get(candidate_url, (None, None))
                track = TrackInfo(
                    stream_url=info["url"],
                    title=pretty_title or info.get("title") or query,
                    webpage_url=info.get("webpage_url") or candidate_url,
                    thumbnail=info.get("thumbnail"),
                    duration=info.get("duration"),
                    uploader=pretty_artist or info.get("uploader") or info.get("channel"),
                    source_query=query,
                )
                _put_cached_track(query, track)
                return track
            except Exception as exc:
                last_err = exc
                log.debug("Candidate %s failed (%s), trying next...", candidate_url, exc)

    raise ValueError(f"Could not extract playable audio for {query!r}") from last_err


class MusicPlayer:
    """Per-guild music queue and self-healing streamer for H.A.M.V.I.S."""

    def __init__(
        self,
        default_volume: float = 0.45,
        on_track_start: Callable[[discord.Guild, TrackInfo, str | None, float], Awaitable[None]]
        | None = None,
    ) -> None:
        self._queues: dict[int, deque[str]] = {}
        self._current: dict[int, TrackInfo | None] = {}
        self._started_at: dict[int, float | None] = {}
        self._elapsed_sec: dict[int, float] = {}
        self._paused: dict[int, bool] = {}
        self._volumes: dict[int, float] = {}
        self._default_volume = default_volume
        self._on_track_start = on_track_start
        self._locks: dict[int, asyncio.Lock] = {}
        # Monotonic playback generation per guild — prevents stale _after_track callbacks from skipping
        self._gen: dict[int, int] = {}
        # 2-track ahead prefetch cache: guild_id -> {query: TrackInfo}
        self._prefetch_cache: dict[int, dict[str, TrackInfo]] = {}
        self._prefetch_tasks: dict[int, asyncio.Task] = {}

    def _queue(self, guild_id: int) -> deque[str]:
        q = self._queues.get(guild_id)
        if q is None:
            q = self._queues[guild_id] = deque()
        return q

    def _lock(self, guild_id: int) -> asyncio.Lock:
        lock = self._locks.get(guild_id)
        if lock is None:
            lock = self._locks[guild_id] = asyncio.Lock()
        return lock

    def get_volume(self, guild_id: int) -> float:
        return self._volumes.get(guild_id, self._default_volume)

    def current_track(self, guild_id: int) -> str | None:
        info = self._current.get(guild_id)
        return info.title if info else None

    def is_paused(self, guild_id: int) -> bool:
        return bool(self._paused.get(guild_id, False))

    def queue_list(self, guild_id: int) -> list[str]:
        return list(self._queue(guild_id))

    async def warmup_spotify_playlist(self, url: str) -> None:
        """Pre-fetch Spotify playlist metadata on startup so 'play my playlist' is instant."""
        if not url or not _SPOTIFY_URL_RE.search(url):
            return
        try:
            await resolve_spotify_url(url, use_cache=False)
        except Exception as exc:
            log.debug("Spotify playlist warmup skipped: %s", exc)

    def _start_stream(
        self,
        vc: discord.VoiceClient,
        track: TrackInfo,
        *,
        start_sec: float = 0.0,
        announce: bool = True,
        retry_count: int = 0,
    ) -> None:
        guild_id = vc.guild.id
        my_gen = self._gen.get(guild_id, 0) + 1
        self._gen[guild_id] = my_gen
        self._current[guild_id] = track
        self._elapsed_sec[guild_id] = start_sec
        started_wall = time.monotonic()
        self._started_at[guild_id] = started_wall
        self._paused[guild_id] = False
        loop = asyncio.get_running_loop()

        def _after_track(error: Exception | None) -> None:
            if error:
                log.error("Music playback error: %s", error)
            if self._gen.get(guild_id) != my_gen:
                return
            played_dur = time.monotonic() - started_wall
            # Self-healing: if a stream died in <1.5s on a real song (expired URL / 403),
            # re-extract a fresh stream URL once instead of skipping the song!
            if (
                retry_count == 0
                and played_dur < 1.5
                and (track.duration or 30) > 15
                and (track.webpage_url or track.source_query)
            ):
                log.warning(
                    "Stream ended prematurely (%.2fs) for %r — refreshing URL and retrying once.",
                    played_dur,
                    track.title,
                )
                asyncio.run_coroutine_threadsafe(
                    self._retry_fresh_stream(vc, track, start_sec, my_gen), loop
                )
                return
            asyncio.run_coroutine_threadsafe(self._play_next(vc), loop)

        before = (
            f"-ss {start_sec:.1f} {_FFMPEG_BEFORE_OPTS}"
            if start_sec > 0.5
            else _FFMPEG_BEFORE_OPTS
        )
        source = discord.FFmpegPCMAudio(
            track.stream_url,
            before_options=before,
            options=_FFMPEG_OPTS,
        )
        transformed = discord.PCMVolumeTransformer(source, volume=self.get_volume(guild_id))
        if vc.is_playing() or vc.is_paused():
            stop_audio_only(vc)
        vc.play(transformed, after=_after_track)

        if start_sec > 0.5:
            log.info("Resumed in #%s at %.1fs: %s", vc.channel.name, start_sec, track.title)
        else:
            log.info("Now playing in #%s: %s", vc.channel.name, track.title)
            if announce and self._on_track_start:
                q = self._queue(guild_id)
                up_next = q[0] if q else None
                asyncio.create_task(
                    self._on_track_start(vc.guild, track, up_next, self.get_volume(guild_id))
                )

    async def _retry_fresh_stream(
        self,
        vc: discord.VoiceClient,
        old_track: TrackInfo,
        start_sec: float,
        expected_gen: int,
    ) -> None:
        guild_id = vc.guild.id
        if self._gen.get(guild_id) != expected_gen or not vc.is_connected():
            return
        _invalidate_cached_track(old_track.source_query)
        target = old_track.webpage_url or old_track.source_query
        try:
            fresh = await asyncio.to_thread(_extract_stream_sync, target, bypass_cache=True)
            if self._gen.get(guild_id) == expected_gen and vc.is_connected():
                self._start_stream(vc, fresh, start_sec=start_sec, announce=False, retry_count=1)
                return
        except Exception as exc:
            log.warning("Fresh stream retry failed for %r: %s — advancing queue.", old_track.title, exc)
        if self._gen.get(guild_id) == expected_gen and vc.is_connected():
            await self._play_next(vc)

    def _cancel_prefetch(self, guild_id: int) -> None:
        self._prefetch_cache.pop(guild_id, None)
        task = self._prefetch_tasks.pop(guild_id, None)
        if task and not task.done():
            task.cancel()

    def _schedule_prefetch(self, guild_id: int) -> None:
        """Resolve the next 2 queued tracks in the background so even rapid skips are instant."""
        q = self._queue(guild_id)
        if not q:
            return
        targets = list(q)[:2]
        cache = self._prefetch_cache.setdefault(guild_id, {})
        missing = [t for t in targets if t not in cache]
        if not missing:
            return

        old = self._prefetch_tasks.get(guild_id)
        if old and not old.done():
            old.cancel()

        async def _prefetch() -> None:
            for q_item in missing:
                try:
                    track = await asyncio.to_thread(_extract_stream_sync, q_item)
                    if q_item in self._queue(guild_id):
                        self._prefetch_cache.setdefault(guild_id, {})[q_item] = track
                        log.info("Prefetched upcoming track: %s", track.title)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    log.debug("Prefetch failed for %r: %s", q_item, exc)

        self._prefetch_tasks[guild_id] = asyncio.create_task(_prefetch())

    async def resolve_single(self, query: str) -> TrackInfo:
        """Pre-resolve a single song query before announcing playback."""
        return await asyncio.to_thread(_extract_stream_sync, query)

    async def prepare_playlist_first_track(
        self, url: str, *, shuffle: bool = False
    ) -> tuple[str, list[str], TrackInfo]:
        """Resolve Spotify playlist + extract Track #1 (runs in parallel with TTS!)."""
        name, tracks = await resolve_spotify_url(url, use_cache=True)
        if not tracks:
            raise ValueError("Spotify link had no playable tracks.")
        if shuffle:
            random.shuffle(tracks)
        label = name or "your playlist"

        # Try up to 3 leading tracks in case track #1 is region-locked
        last_exc: Exception | None = None
        for idx in range(min(3, len(tracks))):
            try:
                first_track = await asyncio.to_thread(_extract_stream_sync, tracks[idx])
                remaining = tracks[idx + 1 :]
                return label, remaining, first_track
            except Exception as exc:
                last_exc = exc
                log.warning("Playlist track %r failed (%s) — trying next.", tracks[idx], exc)
        raise ValueError("Could not extract playable audio from playlist.") from last_exc

    def start_prepared_playlist(
        self,
        vc: discord.VoiceClient,
        first_track: TrackInfo,
        remaining_queries: list[str],
    ) -> None:
        """Start an already-prepared playlist with 0ms gap right after TTS finishes."""
        guild_id = vc.guild.id
        self._cancel_prefetch(guild_id)
        q = self._queue(guild_id)
        q.clear()
        q.extend(remaining_queries)
        self._start_stream(vc, first_track, start_sec=0.0, announce=True)
        self._schedule_prefetch(guild_id)

    def stop_current_only(self, vc: discord.VoiceClient) -> None:
        """Stop the currently playing song without clearing the upcoming queue."""
        guild_id = vc.guild.id
        self._gen[guild_id] = self._gen.get(guild_id, 0) + 1
        self._current[guild_id] = None
        self._started_at[guild_id] = None
        self._elapsed_sec[guild_id] = 0.0
        self._paused[guild_id] = False
        if vc.is_playing() or vc.is_paused():
            stop_audio_only(vc)

    def play_resolved_now(self, vc: discord.VoiceClient, track: TrackInfo) -> None:
        """Immediately start playing an already-resolved TrackInfo (preserves queue)."""
        guild_id = vc.guild.id
        self._start_stream(vc, track, start_sec=0.0, announce=True)
        self._schedule_prefetch(guild_id)

    async def enqueue_and_play(
        self,
        vc: discord.VoiceClient,
        query: str,
        *,
        play_now: bool = False,
        shuffle: bool = False,
    ) -> tuple[str, int]:
        """Accept a song name, YouTube URL, or Spotify track/playlist URL.

        Returns (description_label, track_count).
        """
        guild_id = vc.guild.id
        if _SPOTIFY_URL_RE.search(query):
            name, tracks = await resolve_spotify_url(query, use_cache=True)
            if not tracks:
                raise ValueError("Spotify link had no playable tracks.")
            if shuffle:
                random.shuffle(tracks)
            label = name or "your playlist"
        else:
            tracks = [query]
            label = query

        q = self._queue(guild_id)
        if play_now:
            self._cancel_prefetch(guild_id)
            self._gen[guild_id] = self._gen.get(guild_id, 0) + 1
            for item in reversed(tracks):
                q.appendleft(item)
            if vc.is_playing() or vc.is_paused():
                stop_audio_only(vc)
            await self._play_next(vc)
        else:
            q.extend(tracks)
            if not vc.is_playing() and not vc.is_paused() and not self.is_paused(guild_id):
                await self._play_next(vc)
            else:
                self._schedule_prefetch(guild_id)

        return label, len(tracks)

    async def _play_next(self, vc: discord.VoiceClient) -> None:
        guild_id = vc.guild.id
        async with self._lock(guild_id):
            if not vc or not vc.is_connected():
                self._current[guild_id] = None
                return

            q = self._queue(guild_id)
            if not q:
                self._current[guild_id] = None
                self._paused[guild_id] = False
                log.info("Music queue finished in guild %s.", guild_id)
                return

            query = q.popleft()
            cache = self._prefetch_cache.get(guild_id)
            track = cache.pop(query, None) if cache else None
            if track is not None:
                log.info("Using prefetched stream for instant playback: %s", track.title)
            else:
                try:
                    track = await asyncio.to_thread(_extract_stream_sync, query)
                except Exception as exc:
                    log.warning("Failed to extract %r: %s — skipping to next.", query, exc)
                    asyncio.create_task(self._play_next(vc))
                    return

            if not vc.is_connected():
                return

            self._start_stream(vc, track, start_sec=0.0, announce=True)
            self._schedule_prefetch(guild_id)

    async def skip(self, vc: discord.VoiceClient) -> bool:
        guild_id = vc.guild.id
        if vc.is_playing() or vc.is_paused() or self.is_paused(guild_id):
            self._gen[guild_id] = self._gen.get(guild_id, 0) + 1
            self._paused[guild_id] = False
            stop_audio_only(vc)
            await self._play_next(vc)
            return True
        return False

    def pause(self, vc: discord.VoiceClient) -> bool:
        guild_id = vc.guild.id
        if vc.is_playing():
            started = self._started_at.get(guild_id)
            if started is not None:
                self._elapsed_sec[guild_id] = self._elapsed_sec.get(guild_id, 0.0) + (
                    time.monotonic() - started
                )
                self._started_at[guild_id] = None
            self._paused[guild_id] = True
            vc.pause()
            log.info(
                "Paused at %.1fs: %s",
                self._elapsed_sec.get(guild_id, 0.0),
                self.current_track(guild_id),
            )
            return True
        return False

    def suspend_for_tts(self, vc: discord.VoiceClient) -> bool:
        """Preserve track position so TTS can speak without losing the song or queue.

        Returns True if music was actively playing (so caller can auto-resume after TTS),
        or False if music was already user-paused / idle.
        """
        guild_id = vc.guild.id
        was_actively_playing = vc.is_playing()
        if was_actively_playing:
            started = self._started_at.get(guild_id)
            if started is not None:
                self._elapsed_sec[guild_id] = self._elapsed_sec.get(guild_id, 0.0) + (
                    time.monotonic() - started
                )
                self._started_at[guild_id] = None
            self._paused[guild_id] = True
        if vc.is_playing() or vc.is_paused():
            self._gen[guild_id] = self._gen.get(guild_id, 0) + 1
            stop_audio_only(vc)
        return was_actively_playing

    def resume(self, vc: discord.VoiceClient) -> bool:
        guild_id = vc.guild.id
        if vc.is_paused():
            self._started_at[guild_id] = time.monotonic()
            self._paused[guild_id] = False
            vc.resume()
            return True

        track = self._current.get(guild_id)
        if self._paused.get(guild_id) and track is not None:
            self._start_stream(
                vc,
                track,
                start_sec=self._elapsed_sec.get(guild_id, 0.0),
                announce=False,
            )
            return True
        return False

    def stop(self, vc: discord.VoiceClient) -> None:
        guild_id = vc.guild.id
        self._gen[guild_id] = self._gen.get(guild_id, 0) + 1
        self._cancel_prefetch(guild_id)
        self._queue(guild_id).clear()
        self._current[guild_id] = None
        self._started_at[guild_id] = None
        self._elapsed_sec[guild_id] = 0.0
        self._paused[guild_id] = False
        if vc.is_playing() or vc.is_paused():
            stop_audio_only(vc)

    def adjust_volume(self, vc: discord.VoiceClient, delta: float) -> float:
        guild_id = vc.guild.id
        new_vol = max(0.05, min(1.5, round(self.get_volume(guild_id) + delta, 2)))
        self._volumes[guild_id] = new_vol
        if isinstance(vc.source, discord.PCMVolumeTransformer):
            vc.source.volume = new_vol
        return new_vol
