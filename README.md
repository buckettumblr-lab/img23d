# img23d — ภาพเดียว → โมเดล 3 มิติ

เว็บแอพอัปโหลดภาพ 1 ภาพ แล้วได้โมเดล 3D (GLB / OBJ) หมุนดูในเบราว์เซอร์ได้
ใช้โมเดล AI โอเพนซอร์ส TripoSR (MIT) รันบน CPU ไม่ต้องมี GPU

## สองโหมดการประมวลผล
- **GPU เครื่องนี้ (คุณภาพสูง)** — เบราว์เซอร์ของผู้ใช้รัน Hunyuan3D-2mini-Turbo ผ่าน WebGPU (ONNX Runtime Web) เซิร์ฟเวอร์แค่ตัดพื้นหลังและเก็บไฟล์
  - ไฟล์โมเดล: huggingface.co/creador/hunyuan3d-2mini-turbo-onnx (Tencent Hunyuan 3D 2.0 Community License — ไม่ครอบคลุม EU/UK/เกาหลีใต้)
  - ต้องเปิดเว็บผ่าน **HTTPS** (WebGPU ใช้ไม่ได้บน http://IP) และใช้ Chrome/Edge รุ่นใหม่
  - ครั้งแรกเบราว์เซอร์โหลดโมเดล ~2.8 GB จากเซิร์ฟเวอร์ แล้วเก็บแคชไว้
- **เซิร์ฟเวอร์ (ร่างเร็ว)** — TripoSR บน CPU ของเซิร์ฟเวอร์ (คุณภาพต่ำกว่า แต่ใช้ได้ทุกเครื่อง)

## ที่อยู่และการเข้าใช้
- เปิดที่ https://somelab.win/img23d/ (HTTPS ใช้โหมด GPU ได้) หรือ http://10.0.0.69/img23d/
- ใช้บัญชี somelab ที่ได้สิทธิ์ img23d ล็อกอิน somelab อยู่แล้วเข้าได้เลย ไม่อย่างนั้นล็อกอินที่หน้านี้ด้วยชื่อกับรหัสผ่านเดียวกัน
- แต่ละคนเห็นเฉพาะงานของตัวเอง งานเก่าก่อนมีล็อกอินเห็นได้เฉพาะผู้ดูแลหลักของ somelab
- บริการรับเฉพาะจากในเครื่อง ที่อยู่เดิม http://10.0.0.69:8090 ใช้ไม่ได้แล้ว
- อัปเดต: `cd ~/img23d && git pull && bash deploy/setup.sh`

## โครงสร้าง
- `app/server.py`  API (FastAPI) + คิวงานทีละ 1 งาน + เก็บประวัติ 50 งานล่าสุดของแต่ละคน
- `app/auth.py`  เข้าใช้ด้วยบัญชี somelab
- `deploy/`  ต่อกับ somelab: บริการ systemd และ Apache
- `app/engine.py`  ตัดพื้นหลัง (rembg) → TripoSR → ส่งออก GLB/OBJ
- `app/static/index.html`  หน้าเว็บ (ใช้เมาส์ล้วนได้)
- `app/static/hy3d.js`  โหมด GPU: Hunyuan3D (DINOv2 → DiT 5 ขั้น → ShapeVAE) + สร้างผิวแบบหยาบ→ละเอียด
- `app/static/gpu3d.js`  marching cubes, ทำผิวเรียบ, สร้าง GLB
- `tools/fetch_hy3d.py`  ดาวน์โหลดไฟล์ ONNX ของ Hunyuan3D มาไว้บนเซิร์ฟเวอร์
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

## ทดสอบ
`python3 tests/test_auth.py` ใช้ engine จำลองกับ somelab จำลอง ไม่แตะข้อมูลจริง

## API
ทุกคำสั่งยกเว้น `login` `logout` `session` `health` ต้องล็อกอินก่อน
- `POST /api/prepare` ตัดพื้นหลังให้โหมด GPU → `POST /api/jobs/{id}/result` (อัปโหลด GLB) / `POST /api/jobs/{id}/fail`
- `POST /api/jobs` (image, remove_bg, resolution 128/192/256/320, fg_ratio) → id
- `GET /api/jobs/{id}` สถานะ, `GET /api/jobs/{id}/model.glb|model.obj|processed.png`
- `GET /api/status`, `GET /api/jobs`, `DELETE /api/jobs/{id}`
