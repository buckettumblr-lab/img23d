#!/usr/bin/env bash
# ติดตั้งเว็บแอพ ภาพเดียว -> โมเดล 3 มิติ (TripoSR บน CPU)
# ใช้: bash install.sh   (รันในโฟลเดอร์ img3d ด้วยผู้ใช้ปกติ ไม่ต้อง sudo นำหน้า)
set -euo pipefail
cd "$(dirname "$0")"
APP_DIR="$(pwd)"
PORT="${PORT:-8090}"
RUN_USER="$(id -un)"

echo "==> [1/7] แพ็กเกจระบบ"
sudo apt-get update -y
sudo apt-get install -y git curl build-essential

echo "==> [2/7] uv (ตัวจัดการ Python)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "==> [3/7] โค้ด TripoSR"
[ -d TripoSR ] || git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git

echo "==> [4/7] Python 3.11 + PyTorch (CPU)"
[ -d .venv ] || uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install -p .venv/bin/python -r requirements.txt
uv pip install -p .venv/bin/python --no-build-isolation "git+https://github.com/tatsy/torchmcubes.git"

echo "==> [5/7] ตัวแสดงโมเดล 3D (model-viewer)"
mkdir -p app/static/vendor
curl -fsSL -o app/static/vendor/model-viewer.min.js \
  https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js || echo "   (ข้าม: หน้าเว็บจะโหลดจาก CDN แทน)"

echo "==> [6/7] ดาวน์โหลดโมเดล AI (~2 GB ครั้งเดียว)"
(cd app && ../.venv/bin/python -c "import engine; engine.load_engine(); print('   โหลดโมเดลสำเร็จ')")

echo "==> [7/7] ตั้งเป็นบริการ systemd (img3d)"
sudo tee /etc/systemd/system/img3d.service >/dev/null <<EOF
[Unit]
Description=Image to 3D web app (TripoSR CPU)
After=network-online.target

[Service]
User=${RUN_USER}
WorkingDirectory=${APP_DIR}/app
Environment=ENGINE=triposr
Environment=TRIPOSR_DIR=${APP_DIR}/TripoSR
Environment=DATA_DIR=${APP_DIR}/data/jobs
Environment=KEEP_JOBS=50
ExecStart=${APP_DIR}/.venv/bin/uvicorn server:app --host 0.0.0.0 --port ${PORT}
Restart=on-failure
Nice=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now img3d
sleep 3
systemctl --no-pager --lines=0 status img3d || true
IP="$(hostname -I | awk '{print $1}')"
echo
echo "เสร็จแล้ว เปิดเว็บที่: http://${IP}:${PORT}"
