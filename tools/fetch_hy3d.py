"""ดาวน์โหลดไฟล์ ONNX ของ Hunyuan3D-2mini-Turbo มาไว้บนเซิร์ฟเวอร์ ให้เบราว์เซอร์ของผู้ใช้โหลดผ่านวง LAN

ที่มา: huggingface.co/creador/hunyuan3d-2mini-turbo-onnx
สัญญาอนุญาต: Tencent Hunyuan 3D 2.0 Community License (ไม่ครอบคลุม EU, UK, เกาหลีใต้)

ใช้: cd ~/img23d && .venv/bin/python tools/fetch_hy3d.py
"""
import json
import os
import sys
import time

from huggingface_hub import hf_hub_download, list_repo_files

REPO = os.environ.get("HY3D_REPO", "creador/hunyuan3d-2mini-turbo-onnx")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "app", "static", "models", "hy3d")

# บทบาท -> ชื่อไฟล์ที่ต้องการ (ตามลำดับความชอบ)
WANT = {
    "conditioner": ["dinov2_giant_1022_int8.onnx"],
    "dit": ["dit_turbo.onnx"],
    "vae_kv": ["vae_kv.onnx"],
    "vae_query": ["vae_query.onnx"],
}


def external_locations(path):
    import onnx
    m = onnx.load(path, load_external_data=False)
    locs = set()
    for t in m.graph.initializer:
        for e in t.external_data:
            if e.key == "location":
                locs.add(e.value)
    return sorted(locs)


def get(name):
    for attempt in range(5):
        try:
            return hf_hub_download(REPO, name, local_dir=OUT)
        except Exception as e:  # noqa: BLE001
            print(f"   ลองใหม่ ({attempt + 1}/5): {e}", flush=True)
            time.sleep(5)
    sys.exit(f"ดาวน์โหลด {name} ไม่สำเร็จ")


def main():
    os.makedirs(OUT, exist_ok=True)
    files = set(list_repo_files(REPO))
    manifest = {"repo": REPO, "data": {}, "sizes": {}, "version": int(time.time())}
    for role, names in WANT.items():
        name = next((n for n in names if n in files), None)
        if not name:
            sys.exit(f"ไม่พบไฟล์สำหรับ {role} ใน {REPO}")
        print(f"==> {role}: {name}", flush=True)
        path = get(name)
        manifest[role] = name
        manifest["sizes"][name] = os.path.getsize(path)
        datas = external_locations(path)
        manifest["data"][name] = datas
        for d in datas:
            print(f"    + {d}", flush=True)
            dp = get(d)
            manifest["sizes"][d] = os.path.getsize(dp)
    for f in os.listdir(OUT):
        p = os.path.join(OUT, f)
        if os.path.isfile(p):
            os.chmod(p, 0o644)
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    gb = sum(manifest["sizes"].values()) / 1e9
    print(f"เสร็จ: {len(manifest['sizes'])} ไฟล์ รวม {gb:.2f} GB")


if __name__ == "__main__":
    main()
