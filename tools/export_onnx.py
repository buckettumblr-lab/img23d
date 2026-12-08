"""แปลง TripoSR เป็น ONNX สำหรับรันบน GPU ของเครื่องผู้ใช้ผ่านเบราว์เซอร์ (WebGPU)

ได้ไฟล์ใน app/static/models/:
  encoder.onnx (+ .data)   ภาพ [1,3,512,512] (RGB 0..1) -> scene_codes [1,3,40,64,64]
  encoder_q8.onnx (+.data) แบบ int8 (เล็กกว่า ~4 เท่า) ถ้าผ่านการตรวจความแม่นยำ
  field.onnx               scene_codes + พิกัดแกน xs[S], ys[R], zs[R] -> density [S,R,R]
  manifest.json            ค่าที่หน้าเว็บต้องใช้ (radius, threshold, ไฟล์ที่ใช้ได้)

ใช้: cd ~/img23d && .venv/bin/python tools/export_onnx.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("TRIPOSR_DIR", os.path.join(ROOT, "TripoSR")))
from tsr.system import TSR  # noqa: E402
from tsr.utils import get_activation  # noqa: E402

OUT = os.environ.get("OUT_DIR", os.path.join(ROOT, "app", "static", "models"))
THRESHOLD = 25.0
OPSET = 17


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image):  # [1,3,512,512] RGB 0..1
        tok = self.m.image_tokenizer(image[:, None])  # B Nv C Nt
        B, Nv, C, Nt = tok.shape
        tok = tok.permute(0, 1, 3, 2).reshape(B, Nv * Nt, C)
        tokens = self.m.tokenizer(B)
        tokens = self.m.backbone(tokens, encoder_hidden_states=tok)
        return self.m.post_processor(self.m.tokenizer.detokenize(tokens))


class Field(nn.Module):
    """ความหนาแน่นบนกริดสม่ำเสมอ ทีละแผ่น (slab) ตามแกน x"""

    def __init__(self, m):
        super().__init__()
        self.decoder = m.decoder
        self.bias = float(m.renderer.cfg.density_bias)
        self.act = get_activation(m.renderer.cfg.density_activation)

    @staticmethod
    def _grid(a, b):  # a -> แกน W (gx), b -> แกน H (gy)
        ga = a[:, None].expand(a.shape[0], b.shape[0])
        gb = b[None, :].expand(a.shape[0], b.shape[0])
        return torch.stack([ga, gb], -1)[None]  # [1, A, B, 2]

    def forward(self, scene_codes, xs, ys, zs):
        p = scene_codes[0]  # [3,40,H,W]
        kw = dict(align_corners=False, mode="bilinear")
        f0 = F.grid_sample(p[0:1], self._grid(xs, ys), **kw)[0].permute(1, 2, 0)  # [S,R,C]
        f1 = F.grid_sample(p[1:2], self._grid(xs, zs), **kw)[0].permute(1, 2, 0)  # [S,R,C]
        f2 = F.grid_sample(p[2:3], self._grid(ys, zs), **kw)[0].permute(1, 2, 0)  # [R,R,C]
        S, R, C = xs.shape[0], ys.shape[0], p.shape[1]
        feat = torch.cat([
            f0[:, :, None, :].expand(S, R, zs.shape[0], C),
            f1[:, None, :, :].expand(S, R, zs.shape[0], C),
            f2[None, :, :, :].expand(S, R, zs.shape[0], C),
        ], -1)
        dens = self.decoder(feat.reshape(-1, 3 * C))["density"]
        return self.act(dens + self.bias).reshape(S, R, zs.shape[0])


def freeze_pos_encoding(m, size=512):
    """คำนวณ positional encoding ของ ViT ที่ขนาด 512 ไว้ล่วงหน้า (ไม่ต้องใช้ bicubic ในกราฟ)"""
    emb = m.image_tokenizer.model.embeddings
    with torch.no_grad():
        n = (size // emb.patch_embeddings.patch_size[0]) ** 2
        dummy = torch.zeros(1, n + 1, emb.position_embeddings.shape[-1])
        frozen = emb.interpolate_pos_encoding(dummy, size, size).clone()
    emb.interpolate_pos_encoding = lambda embeddings, h, w: frozen


def export_lowmem(module, example, path, data_name):
    import onnx
    from onnx import TensorProto, helper, numpy_helper  # noqa: F401
    tmp = path + ".graph"
    with torch.no_grad():
        torch.onnx.export(module, (example,), tmp, input_names=["image"], output_names=["scene_codes"],
                          opset_version=OPSET, do_constant_folding=False, export_params=False,
                          keep_initializers_as_inputs=True)
    g = onnx.load(tmp)
    os.remove(tmp)
    tensors = dict(module.named_parameters())
    tensors.update(dict(module.named_buffers()))
    # weight -> Transpose (ของ nn.Linear): สลับแกนไว้ล่วงหน้า ให้ MatMul รับน้ำหนักตรง ๆ
    # (จำเป็นสำหรับ int8 แบบ MatMulNBits)
    users = {}
    for n in g.graph.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    pre_t, drop = {}, set()
    for name in list(tensors):
        u = users.get(name, [])
        if len(u) == 1 and u[0].op_type == "Transpose" and tensors[name].dim() == 2:
            perm = [a.ints for a in u[0].attribute if a.name == "perm"]
            if not perm or list(perm[0]) == [1, 0]:
                pre_t[name] = u[0].output[0]
                drop.add(id(u[0]))
    if drop:
        nodes = [n for n in g.graph.node if id(n) not in drop]
        del g.graph.node[:]
        g.graph.node.extend(nodes)
    data_path = os.path.join(os.path.dirname(path), data_name)
    keep, offset = [], 0
    with open(data_path, "wb") as f:
        for inp in g.graph.input:
            if inp.name == "image":
                keep.append(inp)
                continue
            if inp.name not in tensors:
                raise KeyError(f"ไม่พบน้ำหนัก {inp.name}")
            arr = tensors[inp.name].detach().cpu()
            if inp.name in pre_t:
                arr = arr.t()
            arr = arr.contiguous().numpy()
            raw = arr.tobytes()
            pad = (-offset) % 64
            f.write(b"\0" * pad)
            offset += pad
            f.write(raw)
            t = TensorProto()
            t.name = pre_t.get(inp.name, inp.name)
            t.data_type = helper.np_dtype_to_tensor_dtype(arr.dtype)
            t.dims.extend(arr.shape)
            t.data_location = TensorProto.EXTERNAL
            for k, v in (("location", data_name), ("offset", str(offset)), ("length", str(len(raw)))):
                e = t.external_data.add()
                e.key, e.value = k, v
            offset += len(raw)
            g.graph.initializer.append(t)
    del g.graph.input[:]
    g.graph.input.extend(keep)
    onnx.save(g, path)


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def ort_run(path, feeds):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return s.run(None, feeds)


def stage_torch(model=None):
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)
    if model is None:
        print("โหลด TripoSR ...")
        model = TSR.from_pretrained(os.environ.get("TRIPOSR_MODEL", "stabilityai/TripoSR"),
                                    config_name="config.yaml", weight_name="model.ckpt")
    model.eval()
    freeze_pos_encoding(model)
    radius = float(model.renderer.cfg.radius)

    torch.manual_seed(0)
    img = torch.rand(1, 3, 512, 512) * 0.2 + 0.4
    enc = Encoder(model).eval()
    field = Field(model).eval()
    import gc
    import onnx

    # ---- ค่าอ้างอิงจาก PyTorch (คำนวณก่อน แล้วคืนหน่วยความจำ) ----
    R, S = 48, 3
    lin = torch.linspace(-1, 1, R)
    xs = lin[10:10 + S].contiguous()
    with torch.no_grad():
        ref_codes = enc(img)
        dens = field(ref_codes, xs, lin, lin)
        g = torch.stack(torch.meshgrid(xs, lin, lin, indexing="ij"), -1) * radius
        ref = model.renderer.query_triplane(model.decoder, g.reshape(-1, 3), ref_codes[0])["density_act"]
        ref = ref.reshape(S, R, R).numpy()
    c_f = cos(dens.numpy(), ref)
    print(f"field torch-vs-tsr cosine={c_f:.6f}", flush=True)
    assert c_f > 0.9999, "Field ไม่ตรงกับ TripoSR"

    # ---- field ----
    field_path = os.path.join(OUT, "field.onnx")
    with torch.no_grad():
        torch.onnx.export(field, (ref_codes, xs, lin, lin), field_path,
                          input_names=["scene_codes", "xs", "ys", "zs"], output_names=["density"],
                          dynamic_axes={"xs": {0: "S"}, "ys": {0: "R"}, "zs": {0: "Rz"},
                                        "density": {0: "S", 1: "R", 2: "Rz"}},
                          opset_version=OPSET, do_constant_folding=True)
    outf = ort_run(field_path, {"scene_codes": ref_codes.numpy(), "xs": xs.numpy(), "ys": lin.numpy(), "zs": lin.numpy()})[0]
    c_fo = cos(outf, ref)
    print(f"field.onnx cosine={c_fo:.6f}", flush=True)
    assert c_fo > 0.9999, "field ONNX ไม่ตรงกับ TripoSR"

    # ---- encoder ----
    # ส่งออกกราฟแบบไม่มีน้ำหนัก แล้วเขียนน้ำหนักลงไฟล์ .data ทีละตัว (ประหยัด RAM)
    t = time.time()
    enc_path = os.path.join(OUT, "encoder.onnx")
    export_lowmem(enc, img, enc_path, "encoder.onnx.data")
    img_np, ref_np = img.numpy(), ref_codes.numpy()
    del enc, field, model, ref_codes
    gc.collect()
    np.save(os.path.join(OUT, "_ref.npy"), ref_np)
    np.save(os.path.join(OUT, "_img.npy"), img_np)
    with open(os.path.join(OUT, "_meta.json"), "w") as f:
        json.dump({"radius": radius}, f)
    print(f"ส่งออก encoder.onnx แล้ว ({time.time() - t:.0f}s)", flush=True)


def verify(out_dir):
    out = ort_run(os.path.join(out_dir, "encoder.onnx"), {"image": np.load(os.path.join(out_dir, "_img.npy"))})[0]
    c = cos(out, np.load(os.path.join(out_dir, "_ref.npy")))
    print(f"encoder.onnx cosine={c:.6f}", flush=True)
    sys.exit(0 if c > 0.9999 else 1)


def finish():
    import subprocess
    me = os.path.abspath(__file__)
    if subprocess.run([sys.executable, me, "--verify", OUT]).returncode != 0:
        sys.exit("encoder ONNX ไม่ตรงกับ PyTorch")
    q8_ok = subprocess.run([sys.executable, me, "--quantize", OUT]).returncode == 0
    if not q8_ok:
        print("ไม่ใช้ int8 (จะใช้ encoder.onnx แบบเต็มแทน)")
        for f in ("encoder_q8.onnx", "encoder_q8.onnx.data"):
            if os.path.exists(os.path.join(OUT, f)):
                os.remove(os.path.join(OUT, f))
    with open(os.path.join(OUT, "_meta.json")) as f:
        radius = json.load(f)["radius"]
    for f in ("_ref.npy", "_img.npy", "_meta.json"):
        os.remove(os.path.join(OUT, f))
    manifest = {
        "radius": radius, "threshold": THRESHOLD, "image_size": 512,
        "encoders": (["encoder_q8.onnx"] if q8_ok else []) + ["encoder.onnx"],
        "field": "field.onnx", "version": int(time.time()),
    }
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("เสร็จ:", manifest)


def quantize(out_dir):
    import logging
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    logging.disable(logging.INFO)
    q8_path = os.path.join(out_dir, "encoder_q8.onnx")
    q = MatMulNBitsQuantizer(onnx.load(os.path.join(out_dir, "encoder.onnx")), bits=8, block_size=32, is_symmetric=True)
    q.process()
    n = sum(1 for x in q.model.model.graph.node if x.op_type == "MatMulNBits")
    onnx.save(q.model.model, q8_path, save_as_external_data=True, all_tensors_to_one_file=True,
              location="encoder_q8.onnx.data", size_threshold=1024)
    del q
    out = ort_run(q8_path, {"image": np.load(os.path.join(out_dir, "_img.npy"))})[0]
    c = cos(out, np.load(os.path.join(out_dir, "_ref.npy")))
    print(f"encoder_q8.onnx: MatMulNBits={n} cosine={c:.6f}", flush=True)
    sys.exit(0 if n > 0 and c > 0.999 else 1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--quantize":
        quantize(sys.argv[2])
    elif len(sys.argv) > 2 and sys.argv[1] == "--verify":
        verify(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--torch":
        stage_torch()
    else:
        import subprocess
        if subprocess.run([sys.executable, os.path.abspath(__file__), "--torch"]).returncode != 0:
            sys.exit("ส่งออกไม่สำเร็จ")
        finish()
