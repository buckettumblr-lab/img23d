# img23d — ภาพเดียว → โมเดล 3 มิติ

เว็บแอพอัปโหลดภาพ 1 ภาพ แล้วได้โมเดล 3D (GLB / OBJ) หมุนดูในเบราว์เซอร์ได้
ใช้โมเดล AI โอเพนซอร์ส TripoSR (MIT) รันบน CPU ไม่ต้องมี GPU

## โครงสร้าง
- `app/server.py`  API (FastAPI) + คิวงานทีละ 1 งาน + เก็บประวัติ 50 งานล่าสุด
- `app/engine.py`  ตัดพื้นหลัง (rembg) → TripoSR → ส่งออก GLB/OBJ
- `app/static/index.html`  หน้าเว็บ (ใช้เมาส์ล้วนได้)
- `install.sh`  ติดตั้งทั้งหมด + ตั้งบริการ systemd ชื่อ `img3d` พอร์ต 8090
- `data/jobs/`  ไฟล์งาน (สร้างอัตโนมัติ)

## คำสั่งที่ใช้บ่อย
- ดูสถานะ: `sudo systemctl status img3d`
- ดู log: `sudo journalctl -u img3d -f`
- รีสตาร์ต: `sudo systemctl restart img3d`

## ตั้งค่า (แก้ใน /etc/systemd/system/img3d.service)
- `ENGINE=mock`  ทดสอบหน้าเว็บโดยไม่ใช้ AI
- `THREADS`  จำนวนคอร์ CPU ที่ใช้ (ค่าเริ่มต้น = ทุกคอร์)
- `KEEP_JOBS`  จำนวนงานที่เก็บไว้
- `MAX_UPLOAD_MB`  ขนาดไฟล์สูงสุด (ค่าเริ่มต้น 15)

## API
- `POST /api/jobs` (image, remove_bg, resolution 128/192/256/320, fg_ratio) → id
- `GET /api/jobs/{id}` สถานะ, `GET /api/jobs/{id}/model.glb|model.obj|processed.png`
- `GET /api/status`, `GET /api/jobs`, `DELETE /api/jobs/{id}`
