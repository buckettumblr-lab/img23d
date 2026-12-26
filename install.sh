#!/usr/bin/env bash
# ติดตั้งเว็บแอพ ภาพเดียว -> โมเดล 3 มิติ (TripoSR บน CPU)
# ใช้: bash install.sh   (รันในโฟลเดอร์ img3d ด้วยผู้ใช้ปกติ ไม่ต้อง sudo นำหน้า)
set -euo pipefail
[ -r /etc/somelab-keys/img23d ] || { echo "ต้องติดตั้ง somelab ก่อน: sudo bash /var/www/html/somelab/deploy/setup.sh" >&2; exit 1; }
cd "$(dirname "$0")"

echo "==> [1/8] แพ็กเกจระบบ"
sudo apt-get update -y
sudo apt-get install -y git curl build-essential

echo "==> [2/8] uv (ตัวจัดการ Python)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "==> [3/8] โค้ด TripoSR"
[ -d TripoSR ] || git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git

echo "==> [4/8] Python 3.11 + PyTorch (CPU)"
[ -d .venv ] || uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install -p .venv/bin/python -r requirements.txt
# --no-sources: ไม่ให้ดึง torch รุ่น CUDA ตามที่ torchmcubes ระบุไว้
uv pip install -p .venv/bin/python --no-sources --no-build-isolation "git+https://github.com/tatsy/torchmcubes.git"

echo "==> [5/8] ไลบรารีหน้าเว็บ (model-viewer, ONNX Runtime Web)"
mkdir -p app/static/vendor/ort
curl -fsSL -o app/static/vendor/model-viewer.min.js \
  https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js || echo "   (ข้าม: หน้าเว็บจะโหลดจาก CDN แทน)"
ORT_VER=1.31.1
for f in ort.webgpu.bundle.min.mjs ort-wasm-simd-threaded.asyncify.mjs ort-wasm-simd-threaded.asyncify.wasm; do
  [ -s "app/static/vendor/ort/$f" ] || curl -fsSL -o "app/static/vendor/ort/$f" "https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/$f"
done

echo "==> [6/8] ดาวน์โหลดโมเดล AI (~2 GB ครั้งเดียว)"
(cd app && ../.venv/bin/python -c "import engine; engine.load_engine(); print('   โหลดโมเดลสำเร็จ')")

echo "==> [7/8] ไฟล์โมเดล Hunyuan3D สำหรับ GPU ของเครื่องผู้ใช้ (~2.8 GB ครั้งเดียว)"
if [ -s app/static/models/hy3d/manifest.json ] && [ "${FORCE_HY3D:-0}" != "1" ]; then
  echo "   มีอยู่แล้ว ข้าม (บังคับโหลดใหม่: FORCE_HY3D=1 bash install.sh)"
else
  .venv/bin/python tools/fetch_hy3d.py || echo "   โหลดไม่สำเร็จ: ใช้ได้เฉพาะโหมดเซิร์ฟเวอร์ (CPU)"
fi
# ไฟล์ ONNX ของ TripoSR แบบเก่า (ไม่ใช้แล้ว)
rm -f app/static/models/encoder*.onnx* app/static/models/field.onnx app/static/models/manifest.json

echo "==> [8/8] ตั้งเป็นบริการ systemd (img3d) และเปิดที่ /img23d/"
bash deploy/setup.sh
echo "(โหมด GPU เครื่องผู้ใช้ต้องเปิดผ่าน HTTPS — ดู README)"
