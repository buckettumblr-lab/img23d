#!/usr/bin/env bash
# ต่อ img23d เข้ากับ somelab (รันด้วยผู้ใช้ที่ติดตั้ง img23d ไม่ต้องใส่ sudo นำหน้า รันซ้ำได้)
# สิ่งที่ทำ
#   1) บริการ systemd img3d: รับเฉพาะจากในเครื่อง (127.0.0.1:8090) คนอื่นเข้าผ่าน /img23d/ ที่ต้องล็อกอิน
#   2) ตั้งค่า Apache เฉพาะ /img23d
# ไม่โหลดโมเดล AI ใหม่ ไม่ลบงานเดิม ไม่ใช้ SQL
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN_USER="$(id -un)"
[ "$RUN_USER" != root ] || { echo "ให้รันด้วยผู้ใช้ปกติ ไม่ต้องใส่ sudo" >&2; exit 1; }
[ -x "$APP_DIR/.venv/bin/uvicorn" ] || { echo "ยังไม่ได้ติดตั้ง ให้รัน bash $APP_DIR/install.sh ก่อน" >&2; exit 1; }
[ -r /etc/somelab-keys/img23d ] || { echo "ยังไม่มี key ให้รัน sudo bash /var/www/html/somelab/deploy/setup.sh ก่อน" >&2; exit 1; }
curl -fsS -o /dev/null 'http://127.0.0.1/somelab/api.php?a=health' || { echo "somelab ยังไม่พร้อม" >&2; exit 1; }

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
ExecStart=${APP_DIR}/.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8090 --no-proxy-headers
Restart=on-failure
Nice=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable -q img3d
sudo systemctl restart img3d

sudo install -m 644 "$APP_DIR/deploy/img23d.conf" /etc/apache2/conf-available/img23d.conf
sudo a2enmod -q proxy proxy_http >/dev/null
sudo a2enconf -q img23d >/dev/null
if sudo apachectl configtest; then
  sudo systemctl reload apache2
else
  sudo a2disconf -q img23d
  echo "ตั้งค่า Apache ไม่ผ่าน ยกเลิกส่วนนี้แล้ว" >&2
  exit 1
fi
for _ in $(seq 60); do
  curl -fsS -o /dev/null http://127.0.0.1/img23d/api/health 2>/dev/null && { echo "พร้อมใช้งาน: https://somelab.win/img23d/ และ http://10.0.0.69/img23d/"; exit 0; }
  sleep 1
done
echo "บริการยังไม่ตอบ ดูสาเหตุ: journalctl -u img3d -n 30" >&2
exit 1
