# H.A.M.V.I.S — Discord Voice Assistant Bot

**H.A.M.V.I.S** is a real-time Discord voice assistant inspired by J.A.R.V.I.S. It automatically joins voice channels, listens for **"Hey Jarvis"** / **"Hey Hamvis"**, answers questions with a British neural voice, plays YouTube Music & Spotify playlists with interactive Discord buttons, and supports owner-only voice moderation commands.

## Features

- **Smart Auto-Join & Follow:** Automatically follows owners across voice channels (with primary-owner priority), joins the first person to enter when idle, and moves to the busiest channel when owners leave.
- **3-Tier Low-Latency Listening:** Local **Silero Neural VAD** → **Deepgram Nova-3** (keyterm-boosted) → **Groq `whisper-large-v3`** (Arabic/English refinement & fallback) → local **`faster-whisper` (`base`)**.
- **AI Brain & Tool Calling:** Powered by Google **Gemini** with conversational memory, hands-free post-wake (`10s`) and post-answer (`8s`) follow-up windows, and direct action execution.
- **Built-in Music Player:**
  - Exact studio track lookup via **YouTube Music (`ytmusicapi`)** + warm `yt-dlp` Opus streaming & LRU track cache.
  - Public **Spotify playlist/track/album** resolver (no Spotify API key required) with parallel Track #1 resolution and 2-track ahead prefetching for instant skips.
  - Exact second-level **pause/resume** across TTS Q&A interruptions, silent voice queueing (`queue <song>`), self-healing stream retries, and **interactive `#spam` buttons** (Pause/Resume, Skip, Stop, Queue, Vol -, Vol +).
- **Owner-Only Voice Moderation:** `kick <name>`, `mute`/`shut <name> up`, `unmute <name>`, `wake <name> up` (bounces muted/deafened members between channels until they unmute/undeafen), and `leave`/`disconnect`.
- **Discord DAVE E2EE Compatible:** Includes `py-cord 2.8.1` + `davey` AEAD/RTP-padding/SocketReader/PacketRouter patches.

## Project Structure

- `bot.py` — Discord client, auto-follow voice state, command routing, interactive `#spam` controls, and moderation actions
- `listener.py` — `py-cord` DAVE patches, Silero neural VAD, 3-tier STT (`Deepgram` / `Groq` / `faster-whisper`), and wake-word/command parser
- `brain.py` — Async Google Gemini conversational brain with function tool declarations
- `music.py` — YouTube Music + warm `yt-dlp` + Spotify embed music player with prefetching & caching
- `tts.py` — Microsoft Edge Neural TTS (`edge-tts`) with local phrase caching and live pipe streaming
- `config.py` — `.env` configuration loader

## Setup

1. **Create a Discord Bot** at the [Discord Developer Portal](https://discord.com/developers/applications):
   - Enable **Server Members Intent** and **Message Content Intent**.
   - Invite with scopes `bot` and permissions: `View Channels`, `Send Messages`, `Connect`, `Speak`, `Move Members`, `Mute Members`.
2. **Install dependencies** (requires Python 3.10+, `ffmpeg`, and `libopus`):
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
3. **Configure `.env`**:
   ```bash
   cp .env.example .env
   ```
   Fill in `DISCORD_TOKEN`, `OWNER_USER_ID`, `GEMINI_API_KEY`, and optionally `DEEPGRAM_API_KEY`, `GROQ_API_KEY`, and `SPOTIFY_PLAYLIST_URL`.
4. **Run H.A.M.V.I.S**:
   ```bash
   .venv/bin/python -u bot.py
   ```

## Text Commands

- `!hamvis join` / `!hamvis leave` — Connect or disconnect from voice
- `!hamvis play <song or URL>` / `!hamvis playlist` / `!hamvis shuffle` — Play music or your saved Spotify playlist
- `!hamvis skip` / `!hamvis pause` / `!hamvis resume` / `!hamvis stop` / `!hamvis queue` — Playback controls
- `!hamvis ask <question>` / `!hamvis say <text>` / `!hamvis status` — AI Q&A, TTS test, and status
