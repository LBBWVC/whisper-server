#!/usr/bin/env python3
"""
transcriber.py — Backfill-Transkription mit faster-whisper large-v3
Holt Episoden ohne vollständiges Transcript aus der DB, transkribiert via Whisper,
schreibt Ergebnis zurück. 8 parallele Worker-Prozesse.
"""

import os, re, json, time, logging, subprocess, tempfile
from multiprocessing import Pool, current_process
import psycopg2
import feedparser
import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(processName)s] %(message)s")
log = logging.getLogger(__name__)

DB_HOST = "localhost"
DB_PORT = 5432
DB_NAME = "vc_db"
DB_USER = "vc_user"
DB_PASS = "vc_password"
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

WORKERS             = 5
MODEL_SIZE          = "large-v3"
COMPUTE_TYPE        = "int8"        # Spart RAM: ~3-4GB pro Instanz statt 6GB
MIN_TRANSCRIPT_LEN  = 1000
MAX_AUDIO_MB        = 2000          # Kein Limit beim Download (lokale Verarbeitung)

RSS_FEEDS = [
    {"name": "Acquired",            "url": "https://feeds.transistor.fm/acquired"},
    {"name": "20VC",                "url": "https://thetwentyminutevc.libsyn.com/rss"},
    {"name": "All-In",              "url": "https://allinchamathjason.libsyn.com/rss"},
    {"name": "a16z Podcast",        "url": "https://feeds.simplecast.com/JGE3yC0V"},
    {"name": "Dwarkesh Podcast",    "url": "https://www.dwarkeshpatel.com/feed"},
    {"name": "Invest Like the Best","url": "https://feeds.megaphone.fm/investlikethebest"},
    {"name": "Sifted",              "url": "https://rss.buzzsprout.com/1877446.rss"},
    {"name": "EUVC",                "url": "https://feeds.acast.com/public/shows/euvc"},
    {"name": "Venture Europe",      "url": "https://feeds.acast.com/public/shows/venture-europe"},
    {"name": "Startuprad.io",       "url": "https://feeds.buzzsprout.com/1409973.rss"},
]


# ── DB ────────────────────────────────────────────────────────────────────────

def get_conn():
    return psycopg2.connect(DATABASE_URL, connect_timeout=10)


def fetch_queue():
    """Holt alle Episoden die kein vollständiges Transcript haben."""
    conn = get_conn()
    cur  = conn.cursor()
    cur.execute("""
        SELECT guid, feed_name, episode_title
        FROM processed_episodes
        WHERE transcript IS NULL OR LENGTH(transcript) < %s
        ORDER BY feed_name, guid;
    """, (MIN_TRANSCRIPT_LEN,))
    rows = cur.fetchall()
    conn.close()
    log.info("Queue: %d episodes to transcribe", len(rows))
    return rows


def write_transcript(guid, transcript):
    conn = get_conn()
    cur  = conn.cursor()
    cur.execute("""
        UPDATE processed_episodes
        SET transcript = %s, transcript_source = 'faster_whisper'
        WHERE guid = %s;
    """, (transcript, guid))
    conn.commit()
    conn.close()


# ── RSS Audio-URL Lookup ──────────────────────────────────────────────────────

def build_guid_map():
    """Parsed alle RSS-Feeds und erstellt guid -> audio_url Mapping."""
    log.info("Parsing %d RSS feeds to build audio URL map...", len(RSS_FEEDS))
    guid_map = {}
    http = httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
    for feed_meta in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_meta["url"])
            count = 0
            for entry in feed.entries:
                guid = getattr(entry, "id", None) or getattr(entry, "link", None)
                if not guid:
                    continue
                audio_url = None
                for enc in getattr(entry, "enclosures", []):
                    if "audio" in enc.get("type", ""):
                        audio_url = enc.get("href") or enc.get("url")
                        break
                if audio_url:
                    guid_map[guid] = audio_url
                    count += 1
            log.info("  %s: %d entries with audio", feed_meta["name"], count)
        except Exception as e:
            log.warning("  %s: RSS error: %s", feed_meta["name"], e)
    http.close()
    log.info("Total guid->audio_url mappings: %d", len(guid_map))
    return guid_map


# ── Audio Processing ──────────────────────────────────────────────────────────

def download_and_compress(audio_url):
    """Lädt Audio herunter und komprimiert zu mono 16kHz 64kbps MP3."""
    raw_path = compressed_path = None
    try:
        log.info("  Downloading: %s", audio_url)
        with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=600, follow_redirects=True) as dl:
            resp = dl.get(audio_url)
            resp.raise_for_status()

        suffix = ".mp3"
        ct = resp.headers.get("content-type", "")
        if "ogg" in ct:   suffix = ".ogg"
        elif "mp4" in ct: suffix = ".mp4"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(resp.content)
            raw_path = f.name

        raw_mb = len(resp.content) / (1024 * 1024)
        compressed_path = raw_path + "_c.mp3"
        log.info("  Downloaded %.1f MB, compressing...", raw_mb)

        result = subprocess.run(
            ["ffmpeg", "-y", "-i", raw_path,
             "-ac", "1", "-ar", "16000", "-b:a", "64k", compressed_path],
            capture_output=True, timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError("ffmpeg failed: " + result.stderr.decode()[-300:])

        compressed_mb = os.path.getsize(compressed_path) / (1024 * 1024)
        log.info("  Compressed to %.1f MB", compressed_mb)

        # Raw löschen, komprimierte Datei zurückgeben
        os.unlink(raw_path)
        raw_path = None
        return compressed_path

    except Exception as e:
        log.error("  Download/compress error: %s", e)
        for p in (raw_path, compressed_path):
            if p:
                try: os.unlink(p)
                except: pass
        return None


# ── Worker ────────────────────────────────────────────────────────────────────

_whisper_model = None   # Pro-Prozess-Singleton

def _init_worker():
    """Initialisiert das Whisper-Modell einmalig pro Worker-Prozess."""
    global _whisper_model
    from faster_whisper import WhisperModel
    proc = current_process().name
    log.info("[%s] Loading faster-whisper large-v3 (int8)...", proc)
    _whisper_model = WhisperModel(MODEL_SIZE, device="cpu", compute_type=COMPUTE_TYPE)
    log.info("[%s] Model ready.", proc)


def transcribe_episode(args):
    """Worker-Funktion: 1 Episode herunterladen, komprimieren, transkribieren."""
    guid, feed_name, episode_title, audio_url = args
    proc = current_process().name
    log.info("[%s] START: %s — %s", proc, feed_name, episode_title)

    compressed = download_and_compress(audio_url)
    if not compressed:
        log.warning("[%s] SKIP (no audio): %s", proc, episode_title)
        return guid, None

    try:
        log.info("[%s] Transcribing with faster-whisper...", proc)
        segments, info = _whisper_model.transcribe(
            compressed,
            beam_size=5,
            language="en",
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments)
        log.info("[%s] DONE: %d chars (lang=%s, dur=%.0fs)",
                 proc, len(text), info.language, info.duration)
        return guid, text
    except Exception as e:
        log.error("[%s] Whisper error: %s", proc, e)
        return guid, None
    finally:
        try: os.unlink(compressed)
        except: pass


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=== Whisper Transcription Worker ===")
    log.info("DB: %s@%s:%d/%s", DB_USER, DB_HOST, DB_PORT, DB_NAME)

    queue = fetch_queue()
    if not queue:
        log.info("Nothing to transcribe. Exiting.")
        return

    log.info("Building RSS audio URL map...")
    guid_map = build_guid_map()

    # Nur Episoden bei denen wir eine Audio-URL haben
    work_items = []
    skipped_no_url = 0
    for guid, feed_name, episode_title in queue:
        audio_url = guid_map.get(guid)
        if audio_url:
            work_items.append((guid, feed_name, episode_title, audio_url))
        else:
            skipped_no_url += 1

    log.info("Work items: %d  |  Skipped (no audio URL in RSS): %d",
             len(work_items), skipped_no_url)

    if not work_items:
        log.info("No items with audio URLs found. Exiting.")
        return

    done = failed = processed = 0
    total = len(work_items)
    with Pool(processes=WORKERS, initializer=_init_worker) as pool:
        for guid, text in pool.imap_unordered(transcribe_episode, work_items, chunksize=1):
            processed += 1
            if text and len(text) >= MIN_TRANSCRIPT_LEN:
                try:
                    write_transcript(guid, text)
                    done += 1
                    log.info("Saved [%d/%d]: %s", done, total, guid[:20])
                except Exception as e:
                    log.error("DB write error (%s): %s", guid[:20], e)
                    failed += 1
            else:
                failed += 1

            # Report progress after each item (or every 5 items for less noise)
            if processed % 1 == 0:
                log.info("Progress: %d/%d processed, %d done, %d failed", processed, total, done, failed)

    log.info("=== FINISHED: %d transcribed, %d failed/short (processed %d/%d) ===", done, failed, processed, total)


if __name__ == "__main__":
    main()
