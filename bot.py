"""H.A.M.V.I.S — Discord Voice Assistant Bot.

Features:
- Automatically joins and follows you into any Discord voice channel you enter.
- Listens in real time for "Hey Jarvis" / "Hey Hamvis".
- Replies with a neural British Jarvis-style voice ("Hey sir.").
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import random
import re
import sys
import time
import warnings

import discord
from discord.ext import commands

from brain import HamvisBrain
from config import config
from listener import (
    WakeWordDetector,
    WakeWordSink,
    get_whisper_model,
    patch_pycord_dave_decryptor,
    warmup_silero_vad,
)
from music import MusicPlayer, TrackInfo
from tts import TTSEngine

# Suppress py-cord's stale DAVE warning (py-cord 2.8+ includes davey decryption in reader.py)
warnings.filterwarnings("ignore", message="Voice reception is currently broken", category=RuntimeWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("discord.voice.receive.reader").setLevel(logging.CRITICAL)
logging.getLogger("discord.opus").setLevel(logging.ERROR)
logging.getLogger("discord.voice.gateway").setLevel(logging.INFO)
logging.getLogger("discord.voice.state").setLevel(logging.INFO)
log = logging.getLogger("hamvis")

patch_pycord_dave_decryptor()

# Ensure libopus is loaded
if not discord.opus.is_loaded():
    discord.opus._load_default()

intents = discord.Intents.default()
intents.voice_states = True
intents.guilds = True
intents.members = True
intents.message_content = True

async def _find_music_channel(guild: discord.Guild) -> discord.TextChannel | None:
    target_name = config.music_channel_name.lower()
    return discord.utils.find(
        lambda c: c.name.lower() == target_name, guild.text_channels
    ) or discord.utils.find(
        lambda c: target_name in c.name.lower(), guild.text_channels
    )


async def _post_queued_embed(guild: discord.Guild, query: str, position: int) -> None:
    """Silently post an Added to Queue embed in #spam without speaking in voice."""
    channel = await _find_music_channel(guild)
    if channel is None:
        return
    embed = discord.Embed(
        title="➕ Added to Queue",
        description=f"**{query}**",
        color=discord.Color.from_rgb(87, 242, 135),
    )
    embed.add_field(name="Position", value=f"`#{position}`", inline=True)
    embed.set_footer(text="H.A.M.V.I.S • Silent Queue")
    try:
        await channel.send(embed=embed)
    except Exception:
        log.warning("Could not post Added to Queue embed in #%s", channel.name)


class NowPlayingView(discord.ui.View):
    """Interactive one-click music controls attached to every Now Playing embed in #spam."""

    def __init__(self, guild_id: int) -> None:
        super().__init__(timeout=None)
        self.guild_id = guild_id

    @discord.ui.button(label="Pause / Resume", emoji="⏯️", style=discord.ButtonStyle.primary, row=0)
    async def btn_pause_resume(self, button: discord.ui.Button, interaction: discord.Interaction) -> None:
        vc = interaction.guild.voice_client if interaction.guild else None
        if not vc or not vc.is_connected():
            await interaction.response.send_message("Not connected to voice, sir.", ephemeral=True)
            return
        if vc.is_playing():
            music.pause(vc)
            await interaction.response.send_message("⏸️ Paused, sir.", ephemeral=True)
        elif vc.is_paused() or music.is_paused(vc.guild.id):
            music.resume(vc)
            await interaction.response.send_message("▶️ Resumed, sir.", ephemeral=True)
        else:
            await interaction.response.send_message("Nothing is playing, sir.", ephemeral=True)

    @discord.ui.button(label="Skip", emoji="⏭️", style=discord.ButtonStyle.secondary, row=0)
    async def btn_skip(self, button: discord.ui.Button, interaction: discord.Interaction) -> None:
        vc = interaction.guild.voice_client if interaction.guild else None
        if not vc or not vc.is_connected():
            await interaction.response.send_message("Not connected to voice, sir.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        if await music.skip(vc):
            await interaction.followup.send("⏭️ Skipped, sir.", ephemeral=True)
        else:
            await interaction.followup.send("Nothing is playing, sir.", ephemeral=True)

    @discord.ui.button(label="Stop", emoji="⏹️", style=discord.ButtonStyle.danger, row=0)
    async def btn_stop(self, button: discord.ui.Button, interaction: discord.Interaction) -> None:
        vc = interaction.guild.voice_client if interaction.guild else None
        if vc and vc.is_connected():
            music.stop(vc)
            await interaction.response.send_message("⏹️ Stopped and cleared the queue, sir.", ephemeral=True)
        else:
            await interaction.response.send_message("Nothing is playing, sir.", ephemeral=True)

    @discord.ui.button(label="Queue", emoji="📜", style=discord.ButtonStyle.secondary, row=0)
    async def btn_queue(self, button: discord.ui.Button, interaction: discord.Interaction) -> None:
        now = music.current_track(self.guild_id)
        q = music.queue_list(self.guild_id)
        lines = [f"**Now playing:** {now or 'Nothing'}"]
        if q:
            preview = "\n".join(f"{i}. {item}" for i, item in enumerate(q[:10], 1))
            extra = f"\n…and {len(q) - 10} more" if len(q) > 10 else ""
            lines.append(f"**Up next ({len(q)}):**\n{preview}{extra}")
        else:
            lines.append("**Up next:** Queue is empty.")
        await interaction.response.send_message("\n".join(lines), ephemeral=True)

    @discord.ui.button(label="Vol -", emoji="🔉", style=discord.ButtonStyle.secondary, row=1)
    async def btn_vol_down(self, button: discord.ui.Button, interaction: discord.Interaction) -> None:
        vc = interaction.guild.voice_client if interaction.guild else None
        if not vc or not vc.is_connected():
            await interaction.response.send_message("Not connected to voice, sir.", ephemeral=True)
            return
        vol = music.adjust_volume(vc, -0.2)
        await interaction.response.send_message(f"🔉 Volume: **{int(vol * 100)}%**", ephemeral=True)

    @discord.ui.button(label="Vol +", emoji="🔊", style=discord.ButtonStyle.secondary, row=1)
    async def btn_vol_up(self, button: discord.ui.Button, interaction: discord.Interaction) -> None:
        vc = interaction.guild.voice_client if interaction.guild else None
        if not vc or not vc.is_connected():
            await interaction.response.send_message("Not connected to voice, sir.", ephemeral=True)
            return
        vol = music.adjust_volume(vc, 0.2)
        await interaction.response.send_message(f"🔊 Volume: **{int(vol * 100)}%**", ephemeral=True)


async def _post_now_playing(
    guild: discord.Guild,
    track: TrackInfo,
    up_next: str | None,
    volume: float,
) -> None:
    """Post a clean Now Playing embed with interactive buttons in the music text channel (#spam)."""
    channel = await _find_music_channel(guild)
    if channel is None:
        return

    embed = discord.Embed(
        title="🎵 Now Playing",
        description=f"**[{track.title}]({track.webpage_url})**" if track.webpage_url else f"**{track.title}**",
        color=discord.Color.from_rgb(0, 180, 216),
    )
    if track.thumbnail:
        embed.set_thumbnail(url=track.thumbnail)
    if track.duration:
        mins, secs = divmod(int(track.duration), 60)
        embed.add_field(name="Duration", value=f"`{mins}:{secs:02d}`", inline=True)
    embed.add_field(name="Volume", value=f"`{int(volume * 100)}%`", inline=True)
    if up_next:
        embed.add_field(name="Up Next", value=up_next, inline=False)
    if track.uploader:
        embed.set_footer(text=f"H.A.M.V.I.S • {track.uploader}")

    try:
        await channel.send(embed=embed, view=NowPlayingView(guild.id))
    except Exception:
        log.warning("Could not post Now Playing embed in #%s", channel.name)


bot = commands.Bot(command_prefix="!hamvis ", intents=intents)
tts = TTSEngine(voice=config.tts_voice, cache_dir=config.cache_dir)
music = MusicPlayer(default_volume=0.45, on_track_start=_post_now_playing)
brain = HamvisBrain(api_key=config.gemini_api_key, model=config.gemini_model)

# Per-guild lock to avoid race conditions when switching channels quickly
_guild_locks: dict[int, asyncio.Lock] = {}
# Latest desired voice channel ID per guild (prevents stale joins from racing rapid moves)
_desired_channel: dict[int, int | None] = {}
# Active "wake <member>" channel-bounce tasks per guild
_wake_tasks: dict[int, asyncio.Task] = {}
# Active 5-minute idle-joke background tasks & per-guild toggle (default: ON)
_idle_joke_tasks: dict[int, asyncio.Task] = {}
_joke_mode: dict[int, bool] = {}
IDLE_JOKE_INTERVAL_SEC = 600.0  # 10 minutes without speaking or playing music

_THINKING_FILLERS = (
    "One moment, sir.",
    "Let me check, sir.",
    "Thinking on that, sir.",
    "Just a second, sir.",
    "Looking into it, sir.",
)


def _is_joke_mode_on(guild_id: int) -> bool:
    return _joke_mode.get(guild_id, True)


def _stop_wake_task(guild_id: int) -> bool:
    task = _wake_tasks.pop(guild_id, None)
    if task and not task.done():
        task.cancel()
        return True
    return False


def _stop_idle_joke_task(guild_id: int) -> None:
    task = _idle_joke_tasks.pop(guild_id, None)
    if task and not task.done():
        task.cancel()


def _get_guild_lock(guild_id: int) -> asyncio.Lock:
    lock = _guild_locks.get(guild_id)
    if lock is None:
        lock = _guild_locks[guild_id] = asyncio.Lock()
    return lock


def _is_owner(user_id: int) -> bool:
    return bool(config.owner_user_ids) and user_id in config.owner_user_ids


def _should_follow(member: discord.Member) -> bool:
    if member.bot:
        return False
    if not config.owner_user_ids:
        return True
    return member.id in config.owner_user_ids


# Spoken codename or Dr/Prof name -> normalized Discord display-name / username fragments
# (includes common Whisper phonetic variants)
CODENAME_TARGETS: dict[str, list[str]] = {
    # Seif -> DRALLAMOHSEN
    "seif": ["drallamohsen", "allamohsen", "alaamohsen"],
    "saif": ["drallamohsen", "allamohsen", "alaamohsen"],
    "safe": ["drallamohsen", "allamohsen", "alaamohsen"],
    "save": ["drallamohsen", "allamohsen", "alaamohsen"],
    "seth": ["drallamohsen", "allamohsen", "alaamohsen"],
    "alaa": ["drallamohsen", "allamohsen", "alaamohsen"],
    "mohsen": ["drallamohsen", "allamohsen", "alaamohsen"],
    "dralaa": ["drallamohsen", "allamohsen", "alaamohsen"],
    "drallamohsen": ["drallamohsen", "allamohsen", "alaamohsen"],
    "dralaamohsen": ["drallamohsen", "allamohsen", "alaamohsen"],
    "dralamosin": ["drallamohsen", "allamohsen", "alaamohsen"],
    # Hassan -> DRAMROTHMAN
    "hassan": ["dramrothman", "amrothman"],
    "hasan": ["dramrothman", "amrothman"],
    "amr": ["dramrothman", "amrothman"],
    "othman": ["dramrothman", "amrothman"],
    "dramr": ["dramrothman", "amrothman"],
    "dramrothman": ["dramrothman", "amrothman"],
    # Rawan -> Prof waelfikry / Prof waelfkry
    "rawan": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    "rowan": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    "wael": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    "fekry": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    "fikry": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    "profwael": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    "profwaelfkry": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    "profwaelfikry": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "waelfekry", "rawraw"],
    # Amgad -> drkhello
    "amgad": ["drkhello", "khello"],
    "amjad": ["drkhello", "khello"],
    "khello": ["drkhello", "khello"],
    "khelo": ["drkhello", "khello"],
    "drkhello": ["drkhello", "khello"],
    # Norhan -> drhossamhassan
    "norhan": ["drhossamhassan", "hossamhassan"],
    "nourhan": ["drhossamhassan", "hossamhassan"],
    "hossam": ["drhossamhassan", "hossamhassan"],
    "drhossam": ["drhossamhassan", "hossamhassan"],
    "drhossamhassan": ["drhossamhassan", "hossamhassan"],
    # Youstina -> drhananhindy
    "youstina": ["drhananhindy", "hananhindy"],
    "yustina": ["drhananhindy", "hananhindy"],
    "justina": ["drhananhindy", "hananhindy"],
    "hanan": ["drhananhindy", "hananhindy"],
    "hindy": ["drhananhindy", "hananhindy"],
    "drhanan": ["drhananhindy", "hananhindy"],
    "drhananhindy": ["drhananhindy", "hananhindy"],
    # Yehya -> drmakram
    "yehya": ["drmakram", "makram"],
    "yahya": ["drmakram", "makram"],
    "yehia": ["drmakram", "makram"],
    "makram": ["drmakram", "makram"],
    "makrum": ["drmakram", "makram"],
    "mokko": ["drmakram", "makram"],
    "drmakram": ["drmakram", "makram"],
    "drmakrum": ["drmakram", "makram"],
    "drmokko": ["drmakram", "makram"],
    # Dr Ahmed Hamed -> drahmedhamed
    "ahmed": ["drahmedhamed", "ahmedhamed"],
    "hamed": ["drahmedhamed", "ahmedhamed"],
    "drahmed": ["drahmedhamed", "ahmedhamed"],
    "drahmedhamed": ["drahmedhamed", "ahmedhamed"],
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _codename_for_member(member: discord.Member) -> str | None:
    """Return the canonical codename (e.g. 'Seif') if member matches one."""
    canonical = {
        "Seif": ["drallamohsen", "allamohsen"],
        "Hassan": ["dramrothman", "amrothman"],
        "Rawan": ["waelfikry", "waelfkry", "profwaelfikry", "profwaelfkry", "rawraw"],
        "Amgad": ["drkhello", "khello"],
        "Norhan": ["drhossamhassan", "hossamhassan"],
        "Youstina": ["drhananhindy", "hananhindy"],
        "Yehya": ["drmakram", "makram"],
    }
    names = [_norm(n) for n in (member.display_name, member.name, member.global_name) if n]
    for codename, frags in canonical.items():
        if any(f in n for f in frags for n in names):
            return codename
    return None


def _find_voice_member(
    channel: discord.VoiceChannel, query: str, *, exclude_ids: set[int]
) -> discord.Member | None:
    """Match a spoken codename or Discord name against members currently in the voice channel."""
    q_raw = query.lower().strip()
    q_norm = _norm(q_raw)
    if not q_norm:
        return None

    candidates = [m for m in channel.members if not m.bot and m.id not in exclude_ids]
    if not candidates:
        return None

    # Expand spoken codenames (exact or fuzzy match on codename key)
    search_terms: list[str] = [q_norm]
    if q_norm in CODENAME_TARGETS:
        search_terms = CODENAME_TARGETS[q_norm] + search_terms
    else:
        best_alias = max(
            CODENAME_TARGETS.keys(),
            key=lambda k: difflib.SequenceMatcher(None, q_norm, k).ratio(),
        )
        if difflib.SequenceMatcher(None, q_norm, best_alias).ratio() >= 0.72:
            search_terms = CODENAME_TARGETS[best_alias] + search_terms

    # 1. Exact or substring match on normalized display name / username / global name
    for term in search_terms:
        for m in candidates:
            names = [_norm(n) for n in (m.display_name, m.name, m.global_name) if n]
            if any(term == n or term in n or n in term for n in names):
                return m

    # 2. Fuzzy similarity match (also strip leading "dr"/"prof" for better matching like "dr mokko" -> "drmakram")
    def _strip_title(s: str) -> str:
        return re.sub(r"^(?:dr|prof)", "", s)

    best_member: discord.Member | None = None
    best_score = 0.0
    for m in candidates:
        names = [_norm(n) for n in (m.display_name, m.name, m.global_name) if n]
        score = max(
            max(
                difflib.SequenceMatcher(None, term, n).ratio(),
                difflib.SequenceMatcher(None, _strip_title(term), _strip_title(n)).ratio(),
            )
            for term in search_terms
            for n in names
        )
        if score > best_score:
            best_score = score
            best_member = m

    return best_member if best_score >= 0.52 else None


def _start_listening(vc: discord.VoiceClient) -> None:
    """Attach a WakeWordSink to the voice client and start listening."""
    if vc.is_recording():
        try:
            vc.stop_recording()
        except Exception:
            pass

    loop = asyncio.get_running_loop()
    detector = WakeWordDetector(config.extra_wake_phrases)
    sink_ref: list[WakeWordSink] = []
    busy_flag = {"active": False, "gen": 0}
    last_activity = {"ts": time.monotonic()}

    async def _execute_action(
        action: str,
        arg: str | None,
        user_id: int,
        *,
        spoken_reply: str | None = None,
        already_cleaned: bool = False,
    ) -> None:
        if action in ("playlist", "shuffle_playlist"):
            if not config.spotify_playlist_url:
                music.suspend_for_tts(vc)
                await tts.speak(vc, "No Spotify playlist is configured yet, sir.")
                return
            shuffle = action == "shuffle_playlist"
            music.stop(vc)
            # Run Spotify + Track #1 extraction IN PARALLEL with speaking TTS -> 0ms gap after speech!
            prep_task = asyncio.create_task(
                music.prepare_playlist_first_track(config.spotify_playlist_url, shuffle=shuffle)
            )
            await tts.speak(
                vc,
                spoken_reply
                or ("Shuffling your playlist, sir." if shuffle else "Playing your playlist, sir."),
            )
            try:
                label, remaining, first_track = await prep_task
                music.start_prepared_playlist(vc, first_track, remaining)
                log.info(
                    "Started Spotify playlist %r (%d tracks, shuffle=%s)",
                    label,
                    len(remaining) + 1,
                    shuffle,
                )
            except Exception:
                log.exception("Failed to play Spotify playlist")
                await tts.speak(vc, "I could not load the playlist, sir.")
            return

        if action == "play" and arg:
            cleaned_query = arg if already_cleaned else await brain.clean_song_query(arg)
            music.stop_current_only(vc)
            # Run YouTube Music + yt-dlp extraction IN PARALLEL with speaking TTS -> ~0ms gap after speech!
            resolve_task = asyncio.create_task(music.resolve_single(cleaned_query))
            await tts.speak(vc, spoken_reply or config.music_reply)
            try:
                track = await resolve_task
            except Exception:
                log.exception("Failed to find song %r (cleaned=%r)", arg, cleaned_query)
                await tts.speak(vc, "I could not find that song, sir.")
                return
            music.play_resolved_now(vc, track)
            return

        if action == "queue_song" and arg:
            # Silent queue: never interrupts the currently playing song, just posts in #spam!
            cleaned_query = arg if already_cleaned else await brain.clean_song_query(arg)
            try:
                await music.enqueue_and_play(vc, cleaned_query, play_now=False)
                pos = len(music.queue_list(vc.guild.id))
                log.info("Silently queued %r at position #%d", cleaned_query, pos)
                if pos > 0:
                    await _post_queued_embed(vc.guild, cleaned_query, pos)
            except Exception:
                log.exception("Failed to queue song %r", cleaned_query)
            return

        if action == "skip":
            skipped = await music.skip(vc)
            if not skipped:
                await tts.speak(vc, "Nothing is playing, sir.")
            return

        if action == "pause":
            music.pause(vc)
            return

        if action == "resume":
            resumed = music.resume(vc)
            if not resumed:
                await tts.speak(vc, "Nothing is paused, sir.")
            return

        if action == "stop":
            stopped_wake = _stop_wake_task(vc.guild.id)
            music.stop(vc)
            log.info("Stop command (stopped_wake=%s)", stopped_wake)
            await tts.speak(vc, spoken_reply or "Stopped, sir.")
            return

        if action == "wake_member" and arg:
            if not _is_owner(user_id):
                log.info("Blocked wake_member(%r) from non-owner user %s", arg, user_id)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, "Nice try, sir, but only my owner can wake members.")
                return

            mcu_ch = discord.utils.find(
                lambda c: "mcu" in c.name.lower(), vc.guild.voice_channels
            )
            p4l_ch = discord.utils.find(
                lambda c: "p4l" in c.name.lower(), vc.guild.voice_channels
            )
            if not mcu_ch or not p4l_ch:
                log.warning("Could not find both MCU and P4L voice channels in %s", vc.guild.name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, "I could not find both the MCU and P4L channels, sir.")
                return

            # Look in current channel first, then MCU/P4L
            target = _find_voice_member(
                vc.channel, arg, exclude_ids={user_id, bot.user.id if bot.user else 0}
            )
            if target is None:
                for ch in (mcu_ch, p4l_ch):
                    target = _find_voice_member(
                        ch, arg, exclude_ids={user_id, bot.user.id if bot.user else 0}
                    )
                    if target is not None:
                        break

            if target is None or not target.voice or not target.voice.channel:
                log.info("Could not match member %r to wake in %s", arg, vc.guild.name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, f"I could not find {arg} in voice, sir.")
                return

            # Only wake members who are currently muted or deafened
            spoken_name = _codename_for_member(target) or target.display_name
            init_vs = target.voice
            was_muted = bool(init_vs.self_mute or init_vs.mute)
            was_deaf = bool(init_vs.self_deaf or init_vs.deaf)
            if not (was_muted or was_deaf):
                log.info("Skipping wake for %s — not muted or deafened.", target.display_name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(
                        vc,
                        f"I cannot wake {spoken_name} up, sir, because they are neither muted nor deafened.",
                    )
                return

            origin_ch = init_vs.channel
            _stop_wake_task(vc.guild.id)

            _WAKE_UP_QUIPS = [
                f"Ah, welcome back to the land of the living, {spoken_name}. Do try to stay conscious this time.",
                f"Sleeping Beauty has finally risen, sir. {spoken_name} is back in the channel.",
                f"My alarm clock duties are complete, sir. {spoken_name} has reluctantly rejoined society.",
                f"Good morning, {spoken_name}. I do hope the nap was productive.",
                f"Finally awake, {spoken_name}. Another minute and I was going to fetch a defibrillator, sir.",
            ]

            async def _announce_awake() -> None:
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, random.choice(_WAKE_UP_QUIPS))

            async def _bounce_loop(
                member: discord.Member,
                ch_a: discord.VoiceChannel,
                ch_b: discord.VoiceChannel,
                home_ch: discord.VoiceChannel,
                started_muted: bool,
                started_deaf: bool,
            ) -> None:
                log.info(
                    "Starting wake bounce for %s (home=#%s, muted=%s, deaf=%s)",
                    member.display_name,
                    home_ch.name,
                    started_muted,
                    started_deaf,
                )

                def _woke_up(vs: discord.VoiceState) -> bool:
                    cur_muted = bool(vs.self_mute or vs.mute)
                    cur_deaf = bool(vs.self_deaf or vs.deaf)
                    if not cur_muted and not cur_deaf:
                        return True
                    if started_deaf and not cur_deaf:
                        return True
                    if started_muted and not cur_muted:
                        return True
                    return False

                try:
                    for _ in range(30):  # safety cap: 60 seconds max
                        fresh = vc.guild.get_member(member.id)
                        if not fresh or not fresh.voice or not fresh.voice.channel:
                            log.info("Wake bounce ended: %s left voice.", member.display_name)
                            break

                        if _woke_up(fresh.voice):
                            log.info("%s woke up! Returning them to #%s.", member.display_name, home_ch.name)
                            if fresh.voice.channel.id != home_ch.id:
                                await fresh.move_to(home_ch, reason="H.A.M.V.I.S returning awake member")
                            await _announce_awake()
                            break

                        dest = ch_b if fresh.voice.channel.id == ch_a.id else ch_a
                        await fresh.move_to(dest, reason="H.A.M.V.I.S wake-up bounce")

                        # Sleep 2.0s in 0.25s steps so we react almost instantly when they unmute/undeafen!
                        for _ in range(8):
                            await asyncio.sleep(0.25)
                            fresh = vc.guild.get_member(member.id)
                            if not fresh or not fresh.voice or not fresh.voice.channel:
                                return
                            if _woke_up(fresh.voice):
                                log.info("%s woke up! Returning them to #%s.", member.display_name, home_ch.name)
                                if fresh.voice.channel.id != home_ch.id:
                                    await fresh.move_to(home_ch, reason="H.A.M.V.I.S returning awake member")
                                await _announce_awake()
                                return
                except asyncio.CancelledError:
                    log.info("Wake bounce for %s cancelled.", member.display_name)
                    fresh = vc.guild.get_member(member.id)
                    if fresh and fresh.voice and fresh.voice.channel and fresh.voice.channel.id != home_ch.id:
                        try:
                            await fresh.move_to(home_ch, reason="H.A.M.V.I.S wake cancelled — returning member")
                        except Exception:
                            pass
                except discord.Forbidden:
                    log.warning("Missing Move Members permission for wake bounce on %s", member.display_name)
                except Exception:
                    log.exception("Error during wake bounce for %s", member.display_name)
                finally:
                    _wake_tasks.pop(vc.guild.id, None)

            _wake_tasks[vc.guild.id] = asyncio.create_task(
                _bounce_loop(target, mcu_ch, p4l_ch, origin_ch, was_muted, was_deaf)
            )
            if not vc.is_playing():
                if music.is_paused(vc.guild.id):
                    music.suspend_for_tts(vc)
                await tts.speak(vc, f"Waking up {spoken_name}, sir.")
            return

        if action in ("mute_member", "unmute_member") and arg:
            want_mute = action == "mute_member"
            if not _is_owner(user_id):
                log.info("Blocked %s(%r) from non-owner user %s", action, arg, user_id)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, "Nice try, sir, but only my owner can server mute members.")
                return

            target = _find_voice_member(
                vc.channel, arg, exclude_ids={user_id, bot.user.id if bot.user else 0}
            )
            if target is None:
                log.info("Could not match voice member %r to %s in #%s", arg, action, vc.channel.name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, f"I could not find {arg} in this voice channel, sir.")
                return

            try:
                await target.edit(
                    mute=want_mute,
                    reason=f"H.A.M.V.I.S owner voice command ({action})",
                )
                log.info(
                    "Server %smuted %s (%s) in #%s",
                    "" if want_mute else "un",
                    target.display_name,
                    target.id,
                    vc.channel.name,
                )
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    verb = "Muted" if want_mute else "Unmuted"
                    spoken_name = _codename_for_member(target) or target.display_name
                    await tts.speak(vc, f"{verb} {spoken_name}, sir.")
            except discord.Forbidden:
                log.warning("Missing Mute Members permission for %s", target.display_name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, "I need the Mute Members permission to do that, sir.")
            except Exception:
                log.exception("Failed to %s %s", action, target.display_name)
            return

        if action == "leave":
            if config.owner_user_ids and not _is_owner(user_id):
                log.info("Ignoring leave command from non-owner user %s", user_id)
                if not vc.is_playing():
                    await tts.speak(vc, "I only take dismissal orders from my owner, sir.")
                return
            music.stop(vc)
            await tts.speak(vc, spoken_reply or "Goodbye, sir.")
            await leave_voice(vc.guild)
            return

        if action == "kick_voice" and arg:
            if not _is_owner(user_id):
                log.info("Blocked kick_voice(%r) from non-owner user %s", arg, user_id)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, "Nice try, sir, but only my owner can disconnect members.")
                return

            target = _find_voice_member(
                vc.channel, arg, exclude_ids={user_id, bot.user.id if bot.user else 0}
            )
            if target is None:
                log.info("Could not match voice member %r in #%s", arg, vc.channel.name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, f"I could not find {arg} in this voice channel, sir.")
                return

            try:
                await target.move_to(None, reason="Disconnected by H.A.M.V.I.S owner voice command")
                log.info("Disconnected %s (%s) from #%s", target.display_name, target.id, vc.channel.name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    spoken_name = _codename_for_member(target) or target.display_name
                    await tts.speak(vc, f"Disconnected {spoken_name} from the channel, sir.")
            except discord.Forbidden:
                log.warning("Missing Move Members permission to disconnect %s", target.display_name)
                if not vc.is_playing():
                    if music.is_paused(vc.guild.id):
                        music.suspend_for_tts(vc)
                    await tts.speak(vc, "I need the Move Members permission to disconnect people, sir.")
            except Exception:
                log.exception("Failed to disconnect %s from voice", target.display_name)
            return

        if action == "volume_up":
            vol = music.adjust_volume(vc, 0.2)
            log.info("Volume increased to %.0f%%", vol * 100)
            return

        if action == "volume_down":
            vol = music.adjust_volume(vc, -0.2)
            log.info("Volume decreased to %.0f%%", vol * 100)
            return

        if action in ("joke_mode_on", "joke_mode_off"):
            enabled = action == "joke_mode_on"
            _joke_mode[vc.guild.id] = enabled
            last_activity["ts"] = time.monotonic()
            if not enabled:
                tts.interrupt(vc)
            log.info("Joke mode set to %s in guild %s", "ON" if enabled else "OFF", vc.guild.id)
            should_auto_resume = music.suspend_for_tts(vc)
            msg = (
                "Joke mode is now turned on, sir."
                if enabled
                else "Joke mode is now turned off, sir."
            )
            await tts.speak(vc, msg)
            if should_auto_resume:
                music.resume(vc)
            return

    async def on_wake(
        user_id: int,
        transcript: str,
        wav_bytes: bytes,
        high_conf: bool = False,
    ) -> None:
        last_activity["ts"] = time.monotonic()
        # If H.A.M.V.I.S is mid-idle-joke and someone interrupts with "Hey Jarvis", stop the joke immediately!
        if tts.is_interruptible:
            log.info("User %s interrupted idle joke with %r — stopping joke.", user_id, transcript)
            tts.interrupt(vc)

        is_owner = _is_owner(user_id)
        expecting_direct_cmd = transcript.startswith("__CMD__:")
        is_post_answer_followup = transcript.startswith("__FOLLOWUP__:")
        if expecting_direct_cmd:
            clean_transcript = transcript[len("__CMD__:"):]
        elif is_post_answer_followup:
            clean_transcript = transcript[len("__FOLLOWUP__:"):]
        else:
            clean_transcript = transcript

        if is_post_answer_followup or expecting_direct_cmd:
            stripped_fu = re.sub(r"[^\w\s]", "", clean_transcript).strip()
            # Keep short real answers like "yes" / "no" / "ok", only drop tiny non-word grunts
            if len(stripped_fu) < 4 and stripped_fu.lower() not in ("yes", "yep", "no", "nah", "ok", "nah"):
                log.info("Ignoring short filler during follow-up: %r", clean_transcript)
                return

        parsed_action: str | None = None
        parsed_arg: str | None = None

        # Fast-path zero-latency local commands (no Gemini API round-trip!)
        if clean_transcript:
            parse_input = (
                f"Jarvis, {clean_transcript}"
                if (expecting_direct_cmd or is_post_answer_followup)
                else clean_transcript
            )
            action, arg = detector.parse_command(parse_input)
            parsed_action, parsed_arg = action, arg
            log.info(
                "Voice command [user=%s]: action=%s arg=%r (heard %r, high_conf=%s)",
                user_id,
                action,
                arg,
                clean_transcript,
                high_conf,
            )

            # Owner always takes priority; drop overlapping non-owner commands while busy
            if busy_flag["active"] and not is_owner and action != "queue_song":
                log.info("Ignoring overlapping command from non-owner %s while busy.", user_id)
                return

            if action in (
                "playlist",
                "shuffle_playlist",
                "play",
                "queue_song",
                "skip",
                "pause",
                "resume",
                "stop",
                "volume_up",
                "volume_down",
                "joke_mode_on",
                "joke_mode_off",
                "leave",
            ):
                busy_flag["active"] = True
                busy_flag["gen"] += 1
                try:
                    await _execute_action(action, arg, user_id)
                finally:
                    busy_flag["active"] = False
                return

            # Fast-path owner moderation commands when the target member matches locally!
            # Saves 2-3s of Gemini latency AND guarantees exact codename resolution (e.g. Seif vs Hassan).
            if action in ("kick_voice", "wake_member", "mute_member", "unmute_member") and arg:
                exclude = {user_id, bot.user.id if bot.user else 0}
                local_target = _find_voice_member(vc.channel, arg, exclude_ids=exclude)
                if local_target is None and action == "wake_member":
                    for ch in vc.guild.voice_channels:
                        if "mcu" in ch.name.lower() or "p4l" in ch.name.lower():
                            local_target = _find_voice_member(ch, arg, exclude_ids=exclude)
                            if local_target is not None:
                                break
                if local_target is not None or not is_owner:
                    busy_flag["active"] = True
                    try:
                        await _execute_action(action, arg, user_id)
                    finally:
                        busy_flag["active"] = False
                    return

            if action == "wake":
                busy_flag["active"] = True
                busy_flag["gen"] += 1
                try:
                    if not vc.is_playing():
                        if music.is_paused(vc.guild.id):
                            music.suspend_for_tts(vc)
                        await tts.speak(vc, config.wake_reply)
                    else:
                        log.info("Music is playing; opened follow-up window without interrupting track.")
                    if sink_ref:
                        sink_ref[0].open_followup(user_id, duration_sec=10.0, expecting_command=True)
                finally:
                    busy_flag["active"] = False
                return

        if busy_flag["active"] and not is_owner:
            log.info("Ignoring overlapping audio from non-owner %s while busy.", user_id)
            return

        # Route to fast Gemini TEXT API (~0.7s) — avoids Gemini's slow/stalling audio endpoint!
        # (Deepgram Nova-3 + Groq Whisper Large-v3 refinement already give crystal-clear English & Arabic text.)
        busy_flag["active"] = True
        busy_flag["gen"] += 1
        my_req_gen = busy_flag["gen"]
        try:
            member_names = []
            for m in vc.channel.members:
                if m.bot or m.id == user_id:
                    continue
                code = _codename_for_member(m)
                if code:
                    member_names.append(f"{code} ({m.display_name})")
                elif m.display_name != m.name:
                    member_names.append(f"{m.display_name} ({m.name})")
                else:
                    member_names.append(m.display_name)

            gemini_task = asyncio.create_task(
                brain.ask_with_tools(
                    vc.guild.id,
                    clean_transcript,
                    member_names,
                    is_followup=is_post_answer_followup,
                )
            )
            # If Gemini takes >0.85s and music isn't playing, play a quick pre-cached
            # confirmation filler ("One moment, sir.", "Looking into it, sir.") in parallel!
            done_set, _ = await asyncio.wait({gemini_task}, timeout=0.85)
            if not done_set and not vc.is_playing() and not tts.is_speaking and busy_flag["gen"] == my_req_gen:
                if music.is_paused(vc.guild.id):
                    music.suspend_for_tts(vc)
                await tts.speak(vc, random.choice(_THINKING_FILLERS))

            reply, tool_calls = await gemini_task
            log.info("Gemini text reply=%r tools=%r (gate=%r)", reply, tool_calls, transcript)

            # Discard stale response if a newer voice command arrived while Gemini was thinking!
            if busy_flag["gen"] != my_req_gen:
                log.info("Discarding stale Gemini response (gen %d != %d).", my_req_gen, busy_flag["gen"])
                return

            # Safety net: if user explicitly said "Jarvis play/queue <song>" and Gemini forgot
            # to emit the tool call (e.g. said "Right away, sir."), execute it directly!
            if not tool_calls and parsed_action in ("play", "queue_song") and parsed_arg:
                log.info("Fallback executing parsed %s(%r) after empty Gemini tool_calls", parsed_action, parsed_arg)
                await _execute_action(parsed_action, parsed_arg, user_id)
                return

            if tool_calls:
                for tool_name, tool_args in tool_calls:
                    if tool_name == "play_song":
                        if (
                            parsed_action not in ("play", "queue_song")
                            and clean_transcript
                            and not re.search(
                                r"\b(?:play|please|put on|queue|cue|song|music|listen|شغل|شغلي)\b",
                                clean_transcript,
                                re.IGNORECASE,
                            )
                        ):
                            log.warning(
                                "Blocked hallucinated text play_song(%r) — no play intent in %r",
                                tool_args.get("query"),
                                clean_transcript,
                            )
                            continue
                        effective_action = "queue_song" if parsed_action == "queue_song" else "play"
                        await _execute_action(
                            effective_action,
                            str(tool_args.get("query", "")).strip(),
                            user_id,
                            spoken_reply=reply if effective_action == "play" else None,
                            already_cleaned=True,
                        )
                    elif tool_name == "queue_song":
                        await _execute_action(
                            "queue_song",
                            str(tool_args.get("query", "")).strip(),
                            user_id,
                            already_cleaned=True,
                        )
                    elif tool_name == "play_playlist":
                        act = "shuffle_playlist" if tool_args.get("shuffle") else "playlist"
                        await _execute_action(act, None, user_id, spoken_reply=reply)
                    elif tool_name == "skip_track":
                        await _execute_action("skip", None, user_id)
                    elif tool_name == "pause_music":
                        await _execute_action("pause", None, user_id)
                    elif tool_name == "resume_music":
                        await _execute_action("resume", None, user_id)
                    elif tool_name == "stop_music":
                        await _execute_action("stop", None, user_id, spoken_reply=reply)
                    elif tool_name == "adjust_volume":
                        act = "volume_up" if str(tool_args.get("direction", "")).lower() == "up" else "volume_down"
                        await _execute_action(act, None, user_id)
                    elif tool_name == "kick_from_voice":
                        await _execute_action("kick_voice", str(tool_args.get("member_name", "")).strip(), user_id)
                    elif tool_name == "wake_member":
                        await _execute_action("wake_member", str(tool_args.get("member_name", "")).strip(), user_id)
                    elif tool_name == "mute_member":
                        act = "mute_member" if tool_args.get("mute", True) else "unmute_member"
                        await _execute_action(act, str(tool_args.get("member_name", "")).strip(), user_id)
                    elif tool_name == "set_joke_mode":
                        act = "joke_mode_on" if tool_args.get("enabled", True) else "joke_mode_off"
                        await _execute_action(act, None, user_id)
                    elif tool_name == "leave_channel":
                        await _execute_action("leave", None, user_id, spoken_reply=reply)
                return

            if reply and reply.strip().upper() != "IGNORE":
                # If music was actively playing, auto-resume it right after speaking!
                # If the user had manually paused it, keep it paused until they say "resume".
                should_auto_resume = music.suspend_for_tts(vc)
                await tts.speak(vc, reply)
                if should_auto_resume:
                    music.resume(vc)
                elif sink_ref:
                    sink_ref[0].open_followup(user_id, duration_sec=8.0)
        except Exception:
            log.exception("Gemini audio handling failed (gate=%r)", transcript)
            music.suspend_for_tts(vc)
            await tts.speak(vc, "I encountered an error answering that, sir.")
        finally:
            busy_flag["active"] = False

    sink = WakeWordSink(
        vc=vc,
        loop=loop,
        on_wake=on_wake,
        is_bot_speaking=lambda: tts.should_mute_listener,
        owner_user_ids=None if config.listen_all_users else config.owner_user_ids,
        priority_user_ids=config.owner_user_ids,
        whisper_model=config.whisper_model,
        groq_api_key=config.groq_api_key,
        groq_whisper_model=config.groq_whisper_model,
        deepgram_api_key=config.deepgram_api_key,
        deepgram_model=config.deepgram_model,
        extra_wake_phrases=config.extra_wake_phrases,
        silence_rms_threshold=config.silence_rms_threshold,
        silence_duration_sec=config.silence_duration_sec,
        min_speech_sec=config.min_speech_sec,
        max_speech_sec=config.max_speech_sec,
    )
    sink_ref.append(sink)

    def _on_recording_stopped(exc: Exception | None) -> None:
        if exc:
            log.warning("Voice listener stopped with error: %s", exc)
        else:
            log.info("Voice listener stopped cleanly.")

    vc.start_recording(sink, _on_recording_stopped)
    log.info("H.A.M.V.I.S is now listening in #%s", vc.channel.name)

    # Start 5-minute idle-joke watcher for this voice session
    _stop_idle_joke_task(vc.guild.id)

    async def _idle_joke_loop() -> None:
        guild_id = vc.guild.id
        try:
            while vc.is_connected():
                await asyncio.sleep(5.0)
                if not vc.is_connected():
                    break
                # Pause timer when joke mode is off, or when playing music / speaking / busy
                if not _is_joke_mode_on(guild_id) or vc.is_playing() or tts.is_speaking or busy_flag["active"]:
                    last_activity["ts"] = time.monotonic()
                    continue
                if (time.monotonic() - last_activity["ts"]) < IDLE_JOKE_INTERVAL_SEC:
                    continue
                if not any(not m.bot for m in vc.channel.members):
                    last_activity["ts"] = time.monotonic()
                    continue

                last_activity["ts"] = time.monotonic()
                joke = await brain.generate_idle_joke()
                # Re-verify nothing started and joke mode is still on while Gemini generated
                if (
                    not _is_joke_mode_on(guild_id)
                    or not vc.is_connected()
                    or vc.is_playing()
                    or tts.is_speaking
                    or busy_flag["active"]
                    or not any(not m.bot for m in vc.channel.members)
                ):
                    last_activity["ts"] = time.monotonic()
                    continue

                if music.is_paused(guild_id):
                    music.suspend_for_tts(vc)
                log.info("10 min idle in #%s — cracking joke: %r", vc.channel.name, joke)
                await tts.speak(vc, joke, interruptible=True)
                last_activity["ts"] = time.monotonic()
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("Idle joke loop error in guild %s", guild_id)

    _idle_joke_tasks[vc.guild.id] = asyncio.create_task(_idle_joke_loop())


async def _connect_with_retry(channel: discord.VoiceChannel, attempts: int = 3) -> discord.VoiceClient:
    """Connect to a voice channel with timeout + retry so channel switches never leave the listener dead."""
    last_exc: Exception | None = None
    guild_id = channel.guild.id
    for attempt in range(1, attempts + 1):
        if _desired_channel.get(guild_id) != channel.id:
            raise asyncio.CancelledError("Superseded by newer channel move")
        try:
            return await channel.connect(timeout=8.0, reconnect=False)
        except Exception as exc:
            last_exc = exc
            log.warning(
                "Voice connect attempt %d/%d failed for #%s: %s",
                attempt,
                attempts,
                channel.name,
                exc,
            )
            if channel.guild.voice_client:
                try:
                    await channel.guild.voice_client.disconnect(force=True)
                except Exception:
                    pass
            await asyncio.sleep(0.6)
    assert last_exc is not None
    raise last_exc


async def join_and_listen(channel: discord.VoiceChannel) -> discord.VoiceClient | None:
    """Connect (or move) to a voice channel and ensure H.A.M.V.I.S is listening."""
    perms = channel.permissions_for(channel.guild.me)
    if not perms.view_channel or not perms.connect:
        log.warning(
            "Missing permissions to join #%s (view_channel=%s, connect=%s, speak=%s). "
            "Grant H.A.M.V.I.S View Channel, Connect, and Speak on this channel.",
            channel.name,
            perms.view_channel,
            perms.connect,
            perms.speak,
        )
        return None

    guild_id = channel.guild.id
    _desired_channel[guild_id] = channel.id

    async with _get_guild_lock(guild_id):
        # If a newer channel move arrived while waiting for the lock, skip this stale join!
        if _desired_channel.get(guild_id) != channel.id:
            log.info("Skipping stale join for #%s (superseded by newer move).", channel.name)
            return channel.guild.voice_client

        vc: discord.VoiceClient | None = channel.guild.voice_client

        if vc is not None and vc.is_connected():
            if vc.channel.id == channel.id:
                if not vc.is_recording():
                    _start_listening(vc)
                return vc

            # Clean disconnect + reconnect avoids py-cord move_to hangs after stop_recording()
            if vc.is_recording():
                try:
                    vc.stop_recording()
                except Exception:
                    pass
            log.info("Moving from #%s -> #%s", vc.channel.name, channel.name)
            await vc.disconnect(force=True)
            await asyncio.sleep(0.6)
            try:
                vc = await _connect_with_retry(channel)
            except asyncio.CancelledError:
                return channel.guild.voice_client
            await asyncio.sleep(0.4)
            _start_listening(vc)
            return vc

        if vc is not None:
            try:
                await vc.disconnect(force=True)
            except Exception:
                pass
            await asyncio.sleep(0.3)

        log.info("Joining voice channel #%s in %s", channel.name, channel.guild.name)
        try:
            vc = await _connect_with_retry(channel)
        except asyncio.CancelledError:
            return channel.guild.voice_client
        await asyncio.sleep(0.4)
        _start_listening(vc)
        return vc


async def leave_voice(guild: discord.Guild) -> None:
    """Stop listening and disconnect from voice in a guild."""
    _desired_channel[guild.id] = None
    _stop_wake_task(guild.id)
    _stop_idle_joke_task(guild.id)
    tts.interrupt(guild.voice_client)
    async with _get_guild_lock(guild.id):
        vc = guild.voice_client
        if vc is None:
            return
        if vc.is_recording():
            try:
                vc.stop_recording()
            except Exception:
                pass
        if vc.is_connected():
            log.info("Leaving voice channel #%s", vc.channel.name)
            await vc.disconnect(force=False)


def _busiest_voice_channel(guild: discord.Guild) -> discord.VoiceChannel | None:
    """Return the voice channel with the most human members (or None if all are empty)."""
    best_ch: discord.VoiceChannel | None = None
    best_count = 0
    for ch in guild.voice_channels:
        count = sum(1 for m in ch.members if not m.bot)
        if count > best_count:
            best_count = count
            best_ch = ch
    return best_ch


@bot.event
async def on_ready() -> None:
    log.info("H.A.M.V.I.S online as %s (ID: %s)", bot.user, bot.user.id if bot.user else "?")

    # Pre-cache common TTS phrases, warm Gemini async pool, warm Spotify playlist,
    # and pre-load local Whisper fallback concurrently in the background!
    common_phrases = (
        config.wake_reply,
        config.music_reply,
        "Playing your playlist, sir.",
        "Shuffling your playlist, sir.",
        "Stopped, sir.",
        "Goodbye, sir.",
        "Joke mode is now turned on, sir.",
        "Joke mode is now turned off, sir.",
        *_THINKING_FILLERS,
        "Nothing is playing, sir.",
        "Nothing is paused, sir.",
        "I could not find that song, sir.",
        "I only take dismissal orders from my owner, sir.",
        "Nice try, sir, but only my owner can wake members.",
        "Nice try, sir, but only my owner can server mute members.",
        "Nice try, sir, but only my owner can disconnect members.",
    )
    await tts.precache_all(common_phrases)

    if config.deepgram_api_key:
        log.info(
            "Using Deepgram (%s) primary STT + Groq (%s) & local (%s) fallback.",
            config.deepgram_model,
            config.groq_whisper_model,
            config.whisper_model,
        )
    elif config.groq_api_key:
        log.info("Using Groq Whisper (%s) + pre-warmed local fallback.", config.groq_whisper_model)
    # Kick off non-blocking background warmups so we join voice IMMEDIATELY!
    asyncio.create_task(asyncio.to_thread(warmup_silero_vad))
    asyncio.create_task(asyncio.to_thread(get_whisper_model, config.whisper_model))
    asyncio.create_task(brain.warmup())
    if config.spotify_playlist_url:
        asyncio.create_task(music.warmup_spotify_playlist(config.spotify_playlist_url))

    # 1. If any owner is already in a voice channel (in priority order), join them first.
    # 2. Otherwise, join the voice channel with the most humans.
    for guild in bot.guilds:
        target_ch: discord.VoiceChannel | None = None
        for oid in config.owner_user_ids:
            owner = guild.get_member(oid)
            if owner and owner.voice and isinstance(owner.voice.channel, discord.VoiceChannel):
                target_ch = owner.voice.channel
                log.info("Owner %s already in #%s — auto-joining.", owner.display_name, target_ch.name)
                break

        if target_ch is None:
            target_ch = _busiest_voice_channel(guild)
            if target_ch is not None:
                log.info("Joining busiest voice channel #%s on startup.", target_ch.name)

        if target_ch is not None:
            try:
                await join_and_listen(target_ch)
            except Exception:
                log.exception("Failed to auto-join #%s on startup", target_ch.name)
            break


@bot.event
async def on_voice_state_update(
    member: discord.Member,
    before: discord.VoiceState,
    after: discord.VoiceState,
) -> None:
    if member.bot:
        return

    # Ignore mute/deafen/stream toggles within the same channel
    if before.channel == after.channel:
        return

    guild = member.guild
    vc = guild.voice_client
    is_owner = _is_owner(member.id)
    is_primary_owner = config.owner_user_id is not None and member.id == config.owner_user_id

    def _active_owner_channel(exclude_id: int | None = None) -> discord.VoiceChannel | None:
        for oid in config.owner_user_ids:
            if oid == exclude_id:
                continue
            m = guild.get_member(oid)
            if m and m.voice and isinstance(m.voice.channel, discord.VoiceChannel):
                return m.voice.channel
        return None

    if is_owner:
        # Primary owner always wins; co-owner is followed whenever primary owner isn't in voice
        if after.channel is not None and isinstance(after.channel, discord.VoiceChannel):
            if not is_primary_owner and config.owner_user_id is not None:
                primary = guild.get_member(config.owner_user_id)
                if primary and primary.voice and primary.voice.channel:
                    return
            try:
                await join_and_listen(after.channel)
            except Exception:
                log.exception("Failed to follow owner into #%s", after.channel.name)
            return
        # Owner left voice: follow another active owner first, else busiest channel, else leave
        next_ch = _active_owner_channel(exclude_id=member.id) or _busiest_voice_channel(guild)
        if next_ch is not None:
            try:
                await join_and_listen(next_ch)
            except Exception:
                log.exception("Failed to move to #%s", next_ch.name)
        else:
            await leave_voice(guild)
        return

    # Non-owner entered a voice channel: join only if H.A.M.V.I.S isn't already in a channel
    # (and no owner is in voice)
    if after.channel is not None and isinstance(after.channel, discord.VoiceChannel):
        owner_in_voice = _active_owner_channel() is not None
        if (vc is None or not vc.is_connected()) and not owner_in_voice:
            try:
                await join_and_listen(after.channel)
            except Exception:
                log.exception("Failed to join %s in #%s", member, after.channel.name)
        return

    # Non-owner left the channel H.A.M.V.I.S is in: move to busiest channel or disconnect if all empty
    if vc and vc.is_connected() and vc.channel and before.channel and vc.channel.id == before.channel.id:
        if not any(not m.bot for m in vc.channel.members):
            busiest = _busiest_voice_channel(guild)
            if busiest is not None:
                try:
                    await join_and_listen(busiest)
                except Exception:
                    log.exception("Failed to move to busiest channel #%s", busiest.name)
            else:
                await leave_voice(guild)


# --- Optional text commands for quick testing ---
@bot.command(name="join")
async def cmd_join(ctx: commands.Context) -> None:
    """Manually make H.A.M.V.I.S join your voice channel."""
    if not ctx.author.voice or not isinstance(ctx.author.voice.channel, discord.VoiceChannel):
        await ctx.send("Join a voice channel first, sir.")
        return
    await join_and_listen(ctx.author.voice.channel)
    await ctx.send(f"Joined **{ctx.author.voice.channel.name}** and listening, sir.")


@bot.command(name="leave")
async def cmd_leave(ctx: commands.Context) -> None:
    """Disconnect H.A.M.V.I.S from voice."""
    if ctx.guild:
        await leave_voice(ctx.guild)
        await ctx.send("Disconnected, sir.")


@bot.command(name="say")
async def cmd_say(ctx: commands.Context, *, text: str) -> None:
    """Test H.A.M.V.I.S's voice output directly."""
    vc = ctx.guild.voice_client if ctx.guild else None
    if not vc or not vc.is_connected():
        if ctx.author.voice and isinstance(ctx.author.voice.channel, discord.VoiceChannel):
            vc = await join_and_listen(ctx.author.voice.channel)
        else:
            await ctx.send("Join a voice channel first, sir.")
            return
    await tts.speak(vc, text)


@bot.command(name="play", aliases=["p"])
async def cmd_play(ctx: commands.Context, *, query: str) -> None:
    """Play a song name, YouTube URL, or Spotify track/playlist URL."""
    vc = ctx.guild.voice_client if ctx.guild else None
    if not vc or not vc.is_connected():
        if ctx.author.voice and isinstance(ctx.author.voice.channel, discord.VoiceChannel):
            vc = await join_and_listen(ctx.author.voice.channel)
        else:
            await ctx.send("Join a voice channel first, sir.")
            return
    if not vc:
        return
    try:
        label, count = await music.enqueue_and_play(vc, query, play_now=False)
        if count > 1:
            await ctx.send(f"Queued **{count} tracks** from **{label}**, sir.")
        else:
            await ctx.send(f"Playing / queued **{label}**, sir.")
    except Exception as exc:
        await ctx.send(f"Could not play that, sir: `{exc}`")


@bot.command(name="playlist")
async def cmd_playlist(ctx: commands.Context) -> None:
    """Play your saved Spotify playlist."""
    if not config.spotify_playlist_url:
        await ctx.send("No `SPOTIFY_PLAYLIST_URL` configured in `.env`, sir.")
        return
    await cmd_play(ctx, query=config.spotify_playlist_url)


@bot.command(name="shuffle")
async def cmd_shuffle(ctx: commands.Context) -> None:
    """Shuffle and play your saved Spotify playlist."""
    if not config.spotify_playlist_url:
        await ctx.send("No `SPOTIFY_PLAYLIST_URL` configured in `.env`, sir.")
        return
    vc = ctx.guild.voice_client if ctx.guild else None
    if not vc or not vc.is_connected():
        if ctx.author.voice and isinstance(ctx.author.voice.channel, discord.VoiceChannel):
            vc = await join_and_listen(ctx.author.voice.channel)
        else:
            await ctx.send("Join a voice channel first, sir.")
            return
    if not vc:
        return
    label, count = await music.enqueue_and_play(
        vc, config.spotify_playlist_url, play_now=True, shuffle=True
    )
    await ctx.send(f"Shuffling **{count} tracks** from **{label}**, sir.")


@bot.command(name="skip", aliases=["next"])
async def cmd_skip(ctx: commands.Context) -> None:
    """Skip the current track."""
    vc = ctx.guild.voice_client if ctx.guild else None
    if vc and await music.skip(vc):
        await ctx.send("Skipped, sir.")
    else:
        await ctx.send("Nothing is playing, sir.")


@bot.command(name="pause")
async def cmd_pause(ctx: commands.Context) -> None:
    vc = ctx.guild.voice_client if ctx.guild else None
    if vc and music.pause(vc):
        await ctx.send("Paused, sir.")


@bot.command(name="resume")
async def cmd_resume(ctx: commands.Context) -> None:
    vc = ctx.guild.voice_client if ctx.guild else None
    if vc and music.resume(vc):
        await ctx.send("Resumed, sir.")


@bot.command(name="stop")
async def cmd_stop(ctx: commands.Context) -> None:
    vc = ctx.guild.voice_client if ctx.guild else None
    if ctx.guild:
        _stop_wake_task(ctx.guild.id)
    if vc:
        music.stop(vc)
    await ctx.send("Stopped, sir.")


@bot.command(name="queue", aliases=["q"])
async def cmd_queue(ctx: commands.Context) -> None:
    if not ctx.guild:
        return
    now = music.current_track(ctx.guild.id)
    q = music.queue_list(ctx.guild.id)
    lines = [f"**Now playing:** {now or 'Nothing'}"]
    if q:
        preview = "\n".join(f"{i}. {item}" for i, item in enumerate(q[:10], 1))
        extra = f"\n…and {len(q) - 10} more" if len(q) > 10 else ""
        lines.append(f"**Up next ({len(q)}):**\n{preview}{extra}")
    await ctx.send("\n".join(lines))


@bot.command(name="ask")
async def cmd_ask(ctx: commands.Context, *, question: str) -> None:
    """Ask H.A.M.V.I.S a question via Gemini (replies in voice + text)."""
    answer = await brain.ask(ctx.guild.id if ctx.guild else 0, question)
    await ctx.send(answer)
    vc = ctx.guild.voice_client if ctx.guild else None
    if vc and vc.is_connected():
        if vc.is_playing():
            music.stop(vc)
        await tts.speak(vc, answer)


@bot.command(name="jokes", aliases=["jokemode"])
async def cmd_jokes(ctx: commands.Context, state: str = "") -> None:
    """Toggle or check 5-minute idle joke mode (!hamvis jokes on/off)."""
    if not ctx.guild:
        return
    s = state.strip().lower()
    if s in ("on", "true", "enable", "enabled"):
        _joke_mode[ctx.guild.id] = True
    elif s in ("off", "false", "disable", "disabled"):
        _joke_mode[ctx.guild.id] = False
        if ctx.guild.voice_client:
            tts.interrupt(ctx.guild.voice_client)
    elif s:
        await ctx.send("Use `!hamvis jokes on` or `!hamvis jokes off`, sir.")
        return
    status = "ON" if _is_joke_mode_on(ctx.guild.id) else "OFF"
    await ctx.send(f"Joke mode is **{status}**, sir.")


@bot.command(name="status")
async def cmd_status(ctx: commands.Context) -> None:
    """Show H.A.M.V.I.S voice & listener status."""
    vc = ctx.guild.voice_client if ctx.guild else None
    if not vc or not vc.is_connected():
        await ctx.send("H.A.M.V.I.S is standing by (not in a voice channel).")
        return
    await ctx.send(
        f"Connected to **{vc.channel.name}** | "
        f"Listening: `{vc.is_recording()}` | "
        f"Voice: `{config.tts_voice}`"
    )


def main() -> None:
    if not config.discord_token or config.discord_token == "your_bot_token_here":
        log.error(
            "Missing DISCORD_TOKEN. Copy .env.example to .env and set your Discord bot token."
        )
        sys.exit(1)

    bot.run(config.discord_token)


if __name__ == "__main__":
    main()
