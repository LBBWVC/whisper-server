#!/bin/bash
set -euo pipefail

echo "=== Whisper Transcription Server Setup ==="

# ── System-Pakete ─────────────────────────────────────────────────────────────
apt-get update -qq
apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    ffmpeg \
    git curl wget \
    build-essential

echo "System packages installed."

# ── Python-Umgebung ───────────────────────────────────────────────────────────
mkdir -p /opt/whisper
python3 -m venv /opt/whisper/venv
source /opt/whisper/venv/bin/activate

pip install --upgrade pip --quiet
pip install --quiet \
    faster-whisper \
    psycopg2-binary \
    feedparser \
    httpx

echo "Python packages installed."

# ── Whisper-Modell vorab herunterladen ────────────────────────────────────────
echo "Pre-downloading whisper large-v3 model (~3GB)..."
python3 - <<'PYEOF'
from faster_whisper import WhisperModel
print("Downloading model...")
m = WhisperModel("large-v3", device="cpu", compute_type="int8")
print("Model ready.")
PYEOF

echo "Model downloaded and cached."

# ── Transcriber-Script kopieren ───────────────────────────────────────────────
cp /opt/whisper/transcriber.py /opt/whisper/transcriber.py 2>/dev/null || true
# (Script wird via scp übertragen, liegt schon unter /opt/whisper/transcriber.py)

# ── Systemd Service ───────────────────────────────────────────────────────────
cat > /etc/systemd/system/whisper-transcriber.service << 'EOF'
[Unit]
Description=Whisper Transcription Worker
After=network.target
StartLimitIntervalSec=0

[Service]
Type=simple
User=root
WorkingDirectory=/opt/whisper
ExecStart=/opt/whisper/venv/bin/python /opt/whisper/transcriber.py
Restart=on-failure
RestartSec=30
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable whisper-transcriber

echo ""
echo "=== Setup complete ==="
echo "Start with: systemctl start whisper-transcriber"
echo "Logs:       journalctl -fu whisper-transcriber"
