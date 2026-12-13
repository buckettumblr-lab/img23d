"""ตัวแปลงภาพ -> โมเดล 3 มิติ

ENGINE=triposr  ใช้ TripoSR (stabilityai/TripoSR) รันบน CPU
ENGINE=mock     สร้างโมเดลตัวอย่าง (ใช้ทดสอบหน้าเว็บโดยไม่ต้องโหลดโมเดล AI)
"""
import os
import sys
import time

import numpy as np
import trimesh
from PIL import Image

TRIPOSR_DIR = os.environ.get("TRIPOSR_DIR", os.path.join(os.path.dirname(__file__), "..", "TripoSR"))


def _upright(mesh):
    # หมุนให้โมเดลตั้งตรงในตัวแสดงผล glTF (ตามที่ TripoSR ใช้ใน gradio_app)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    return mesh


def _prepare(image, remove_bg, fg_ratio, rembg_session, bg=0.5):
    """ตัดพื้นหลัง จัดวัตถุให้อยู่กลาง แล้ววางบนพื้นสีเดียว
    bg=0.5 พื้นเทา (TripoSR), bg=1.0 พื้นขาว (Hunyuan3D)"""
    image = Image.open(image) if isinstance(image, str) else image
    image.thumbnail((1024, 1024))
    has_alpha = image.mode in ("RGBA", "LA", "P") and image.convert("RGBA").getextrema()[3][0] < 255
    if has_alpha:
        image = image.convert("RGBA")
    elif not remove_bg:
        return image.convert("RGB")
    else:
        import rembg
        image = rembg.remove(image, session=rembg_session)
    arr = np.array(image.convert("RGBA"))
    ys, xs = np.where(arr[..., 3] > 0)
    if len(ys) == 0:
        raise ValueError("ไม่พบวัตถุในภาพหลังตัดพื้นหลัง ลองปิดตัวเลือก 'ตัดพื้นหลัง'")
    fg = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    size = max(fg.shape[:2])
    full = int(size / fg_ratio)
    canvas = np.zeros((full, full, 4), dtype=np.uint8)
    y0, x0 = (full - fg.shape[0]) // 2, (full - fg.shape[1]) // 2
    canvas[y0:y0 + fg.shape[0], x0:x0 + fg.shape[1]] = fg
    f = canvas.astype(np.float32) / 255.0
    rgb = f[..., :3] * f[..., 3:4] + (1 - f[..., 3:4]) * bg
    return Image.fromarray((rgb * 255).astype(np.uint8))


def _post(mesh, smooth):
    """ทำผิวเรียบ (Taubin) ลบรอยขั้นบันไดจาก marching cubes โดยไม่ทำให้โมเดลหดตัว"""
    if smooth:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=10)
    return mesh


class MockEngine:
    name = "mock"

    def __init__(self):
        self._rembg = None

    def run(self, image_path, out_dir, remove_bg=True, resolution=256, fg_ratio=0.85, color=False, smooth=True, progress=lambda s: None):
        progress("preprocess")
        img = _prepare(Image.open(image_path), False, fg_ratio, None)
        img.save(os.path.join(out_dir, "processed.png"))
        progress("model")
        time.sleep(2)
        progress("mesh")
        mesh = trimesh.creation.icosphere(subdivisions=4)
        if color:
            c = np.array(img.resize((1, 1)).getpixel((0, 0)) + (255,), dtype=np.uint8)
            mesh.visual.vertex_colors = np.tile(c, (len(mesh.vertices), 1))
        return _post(mesh, smooth)


class TripoSREngine:
    name = "triposr"

    def __init__(self):
        import torch

        sys.path.insert(0, os.path.abspath(TRIPOSR_DIR))
        from tsr.system import TSR
        import rembg

        torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 4)))
        self.torch = torch
        self.model = TSR.from_pretrained(
            os.environ.get("TRIPOSR_MODEL", "stabilityai/TripoSR"),
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        self.model.renderer.set_chunk_size(int(os.environ.get("CHUNK_SIZE", 8192)))
        self.model.to("cpu")
        self.rembg_session = rembg.new_session()

    def run(self, image_path, out_dir, remove_bg=True, resolution=256, fg_ratio=0.85, color=False, smooth=True, progress=lambda s: None):
        progress("preprocess")
        img = _prepare(Image.open(image_path), remove_bg, fg_ratio, self.rembg_session)
        img.save(os.path.join(out_dir, "processed.png"))
        progress("model")
        with self.torch.no_grad():
            scene_codes = self.model([img], device="cpu")
        progress("mesh")
        try:
            mesh = self.model.extract_mesh(scene_codes, color, resolution=resolution)[0]
        except (MemoryError, RuntimeError) as e:
            if isinstance(e, RuntimeError) and "memory" not in str(e).lower():
                raise
            raise RuntimeError(f"หน่วยความจำ (RAM) ไม่พอสำหรับความละเอียด {resolution} ลองลดระดับลง")
        finally:
            # คืนหน่วยความจำของกริดความละเอียดสูง
            self.model.isosurface_helper = None
        return _post(mesh, smooth)


def load_engine():
    name = os.environ.get("ENGINE", "triposr").lower()
    return MockEngine() if name == "mock" else TripoSREngine()


def export(mesh, out_dir):
    _upright(mesh)
    # ไม่ลงสีเสมอ -> สีเทาดินปั้น ให้เห็นรูปทรงชัด
    mesh.visual = trimesh.visual.ColorVisuals(mesh)
    mesh.visual.vertex_colors = np.tile([190, 188, 182, 255], (len(mesh.vertices), 1)).astype(np.uint8)
    mesh.export(os.path.join(out_dir, "model.glb"))
    mesh.export(os.path.join(out_dir, "model.obj"))
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}
