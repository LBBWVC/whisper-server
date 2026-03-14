# Modal GPU Batch Transcriber

Einmaliger Batch-Job um ~3.138 Podcast-Episoden mit faster-whisper large-v3 auf A100 GPU zu transkribieren.

## Setup

### 1. Dependencies installieren
```bash
pip install -r requirements.txt
```

### 2. Modal Account einrichten
```bash
modal setup
```

### 3. DB-Secret anlegen
```bash
modal secret create podcast-db \
    DB_HOST=95.217.214.13 \
    DB_PORT=5432 \
    DB_NAME=vc_db \
    DB_USER=vc_user \
    DB_PASS=vc_password
```

### 4. (Optional) CPU-Worker auf Hetzner stoppen
```bash
ssh root@89.167.115.141 "systemctl stop whisper-transcriber"
```

### 5. Job starten
```bash
modal run transcribe_batch.py
```

## Architektur

```
Lokal (dein Mac)                    Modal Cloud (A100 GPU)
┌──────────────────┐               ┌──────────────────────┐
│ RSS-Feeds parsen │               │ faster-whisper        │
│ DB: pending holen│──work_items──▶│ large-v3 (float16)   │
│ Ergebnis loggen  │◀──results────│ Download → FFmpeg →   │
└──────────────────┘               │ Transcribe → DB write│
         │                         └──────────────────────┘
         │                                    │
         ▼                                    ▼
    PostgreSQL (95.217.214.13:5432)
    Tabelle: processed_episodes
```

- **Audio-URLs** werden live aus 10 RSS-Feeds per GUID gemappt (nicht in DB gespeichert)
- **Parallelisierung:** Modal skaliert automatisch auf mehrere Container
- **Kosten:** ~$3-6 für den gesamten Backlog (~5-10 Min Wandzeit)
