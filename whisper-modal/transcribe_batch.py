"""
Modal.com GPU Batch-Transkription für Podcast-Episoden.
Nutzt faster-whisper large-v3 auf A100 GPU (float16).

Usage:
    modal secret create podcast-db \
        DB_HOST=95.217.214.13 DB_PORT=5432 DB_NAME=vc_db \
        DB_USER=vc_user DB_PASS=vc_password
    modal run transcribe_batch.py
"""

import os
import subprocess
import tempfile
import logging

import modal
import feedparser
import httpx
import psycopg2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

# ── Modal App ─────────────────────────────────────────────────────────────────

app = modal.App("podcast-transcriber")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("faster-whisper", "psycopg2-binary", "feedparser", "httpx")
)

# ── Config ────────────────────────────────────────────────────────────────────

MIN_TRANSCRIPT_LEN = 50_000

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


# ── Helper: RSS guid→audio_url Map ───────────────────────────────────────────

def build_guid_map() -> dict[str, str]:
    """Parse alle RSS-Feeds → {guid: audio_url}."""
    guid_map = {}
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
    log.info("Total guid→audio_url mappings: %d", len(guid_map))
    return guid_map


# ── Helper: DB ────────────────────────────────────────────────────────────────

def get_db_url() -> str:
    return (
        f"postgresql://{os.environ['DB_USER']}:{os.environ['DB_PASS']}"
        f"@{os.environ['DB_HOST']}:{os.environ.get('DB_PORT', '5432')}"
        f"/{os.environ['DB_NAME']}"
    )


def fetch_pending() -> list[tuple[str, str, str]]:
    """Holt pending Episoden aus DB."""
    conn = psycopg2.connect(get_db_url(), connect_timeout=10)
    cur = conn.cursor()
    cur.execute("""
        SELECT guid, feed_name, episode_title
        FROM processed_episodes
        WHERE transcript IS NULL OR LENGTH(transcript) < %s
        ORDER BY feed_name, guid
    """, (MIN_TRANSCRIPT_LEN,))
    rows = cur.fetchall()
    conn.close()
    return rows


def write_transcript(guid: str, transcript: str):
    conn = psycopg2.connect(get_db_url(), connect_timeout=10)
    cur = conn.cursor()
    cur.execute("""
        UPDATE processed_episodes
        SET transcript = %s, transcript_source = 'faster_whisper_gpu'
        WHERE guid = %s
    """, (transcript, guid))
    conn.commit()
    conn.close()


# ── Modal GPU-Klasse ─────────────────────────────────────────────────────────

@app.cls(
    image=image,
    gpu="A100",
    secrets=[modal.Secret.from_name("podcast-db")],
    timeout=1800,
    container_idle_timeout=60,
    allow_concurrent_inputs=4,
)
class Transcriber:
    @modal.enter()
    def load_model(self):
        from faster_whisper import WhisperModel
        log.info("Loading faster-whisper large-v3 (float16, GPU)...")
        self.model = WhisperModel("large-v3", device="cuda", compute_type="float16")
        log.info("Model ready.")

    @modal.method()
    def transcribe(self, guid: str, feed_name: str, title: str, audio_url: str) -> dict:
        """Download → Compress → Transcribe → Save to DB."""
        raw_path = compressed_path = None
        try:
            # Download
            with httpx.Client(
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=600,
                follow_redirects=True,
            ) as client:
                resp = client.get(audio_url)
                resp.raise_for_status()

            suffix = ".mp3"
            ct = resp.headers.get("content-type", "")
            if "ogg" in ct:
                suffix = ".ogg"
            elif "mp4" in ct:
                suffix = ".mp4"

            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(resp.content)
                raw_path = f.name

            raw_mb = len(resp.content) / (1024 * 1024)

            # Compress
            compressed_path = raw_path + "_c.mp3"
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", raw_path,
                 "-ac", "1", "-ar", "16000", "-b:a", "64k", compressed_path],
                capture_output=True, timeout=600,
            )
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()[-300:]}")

            os.unlink(raw_path)
            raw_path = None

            # Transcribe
            segments, info = self.model.transcribe(
                compressed_path,
                beam_size=5,
                language="en",
                vad_filter=True,
            )
            text = " ".join(seg.text.strip() for seg in segments)

            # Save to DB
            if text and len(text) >= MIN_TRANSCRIPT_LEN:
                write_transcript(guid, text)
                log.info("DONE: %s — %s (%d chars, %.0fs audio)",
                         feed_name, title[:60], len(text), info.duration)
                return {"guid": guid, "status": "done", "chars": len(text)}
            else:
                log.warning("SHORT: %s — %s (%d chars)",
                            feed_name, title[:60], len(text) if text else 0)
                return {"guid": guid, "status": "short",
                        "chars": len(text) if text else 0}

        except Exception as e:
            log.error("ERROR: %s — %s: %s", feed_name, title[:60], e)
            return {"guid": guid, "status": "error", "error": str(e)}
        finally:
            for p in (raw_path, compressed_path):
                if p:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass


# ── Entrypoint ────────────────────────────────────────────────────────────────

@app.local_entrypoint()
def main():
    log.info("=== Modal Podcast Batch Transcriber ===")

    # DB-Env-Vars für lokalen Zugriff (fetch_pending läuft lokal)
    os.environ.setdefault("DB_HOST", "95.217.214.13")
    os.environ.setdefault("DB_PORT", "5432")
    os.environ.setdefault("DB_NAME", "vc_db")
    os.environ.setdefault("DB_USER", "vc_user")
    os.environ.setdefault("DB_PASS", "vc_password")

    # 1. RSS guid_map bauen (lokal)
    log.info("Building RSS audio URL map...")
    guid_map = build_guid_map()

    # 2. Pending Episoden aus DB holen (lokal)
    pending = fetch_pending()
    log.info("Pending episodes: %d", len(pending))

    # 3. Mit guid_map joinen
    work_items = []
    no_url = 0
    for guid, feed_name, title in pending:
        audio_url = guid_map.get(guid)
        if audio_url:
            work_items.append((guid, feed_name, title, audio_url))
        else:
            no_url += 1

    log.info("Work items: %d | No audio URL: %d", len(work_items), no_url)

    if not work_items:
        log.info("Nothing to do.")
        return

    # 4. Parallel auf GPU transkribieren
    transcriber = Transcriber()
    results = list(transcriber.transcribe.starmap(work_items))

    # 5. Zusammenfassung
    done = sum(1 for r in results if r["status"] == "done")
    short = sum(1 for r in results if r["status"] == "short")
    errors = sum(1 for r in results if r["status"] == "error")
    log.info("=== FINISHED: %d done, %d short, %d errors (of %d) ===",
             done, short, errors, len(results))
