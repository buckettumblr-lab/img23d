// ภาพ -> โมเดล 3 มิติ บน GPU ของเครื่องผู้ใช้ (WebGPU + ONNX Runtime Web)
import { edgeTable, triTable } from "./mc_tables.js";

const ORT_DIR = new URL("vendor/ort/", import.meta.url).href;
const MODEL_DIR = new URL("models/", import.meta.url).href;
const CACHE = "img23d-models";
const POINTS_PER_RUN = 1 << 17;

let ort = null, manifest = null, encSession = null, fieldSession = null, adapterInfo = null;

// ---------- ตรวจความพร้อม ----------
export async function checkWebGPU() {
  if (!window.isSecureContext) return { ok: false, reason: "ต้องเปิดผ่าน HTTPS (หรือ localhost) จึงจะใช้ GPU ได้" };
  if (!navigator.gpu) return { ok: false, reason: "เบราว์เซอร์นี้ไม่รองรับ WebGPU (ใช้ Chrome/Edge รุ่นใหม่)" };
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); } catch { /* */ }
  if (!adapter) return { ok: false, reason: "ไม่พบ GPU ที่ใช้ได้ในเครื่องนี้" };
  const i = adapter.info || {};
  adapterInfo = [i.vendor, i.architecture, i.description].filter(Boolean).join(" ") || "GPU";
  try {
    const r = await fetch(MODEL_DIR + "manifest.json", { cache: "no-store" });
    if (!r.ok) throw 0;
    manifest = await r.json();
  } catch { return { ok: false, reason: "เซิร์ฟเวอร์ยังไม่มีไฟล์โมเดล ONNX (รัน tools/export_onnx.py)" }; }
  return { ok: true, name: adapterInfo, sizeMB: null };
}

async function fetchCached(url, onProgress) {
  const key = url + "?v=" + manifest.version;
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* */ }
  if (cache) {
    const hit = await cache.match(key);
    if (hit) { onProgress?.(1); return new Uint8Array(await hit.arrayBuffer()); }
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error("ดาวน์โหลดไม่สำเร็จ: " + url.split("/").pop());
  const total = +r.headers.get("content-length") || 0;
  const reader = r.body.getReader();
  const parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) onProgress?.(got / total);
  }
  const buf = new Uint8Array(got); let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache) {
    try {
      // ลบเวอร์ชันเก่าของไฟล์เดียวกัน
      for (const req of await cache.keys()) if (req.url.startsWith(url + "?v=") && req.url !== key) await cache.delete(req);
      await cache.put(key, new Response(buf));
    } catch { /* พื้นที่ไม่พอ ใช้ต่อได้แต่ไม่แคช */ }
  }
  return buf;
}

async function ensureSessions(onProgress) {
  if (encSession && fieldSession) return;
  if (!manifest) {
    const c = await checkWebGPU();
    if (!c.ok) throw new Error(c.reason);
  }
  if (!ort) {
    ort = await import(ORT_DIR + "ort.webgpu.bundle.min.mjs");
    ort.env.wasm.wasmPaths = ORT_DIR;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  }
  const opts = { executionProviders: ["webgpu"], graphOptimizationLevel: "all" };
  const enc = manifest.encoders[0];
  // น้ำหนักส่วนใหญ่อยู่ในไฟล์ .data
  const prog = [0, 0, 0];
  const report = () => onProgress?.(0.02 * prog[0] + 0.96 * prog[1] + 0.02 * prog[2]);
  const encGraph = await fetchCached(MODEL_DIR + enc, p => { prog[0] = p; report(); });
  const encData = await fetchCached(MODEL_DIR + enc + ".data", p => { prog[1] = p; report(); });
  const fieldGraph = await fetchCached(MODEL_DIR + manifest.field, p => { prog[2] = p; report(); });
  encSession = await ort.InferenceSession.create(encGraph, { ...opts, externalData: [{ path: enc + ".data", data: encData }] });
  fieldSession = await ort.InferenceSession.create(fieldGraph, opts);
}

export async function isModelCached() {
  if (!manifest) return false;
  try {
    const c = await caches.open(CACHE);
    return !!(await c.match(MODEL_DIR + manifest.encoders[0] + ".data?v=" + manifest.version));
  } catch { return false; }
}

const tick = () => new Promise(r => setTimeout(r, 0));

// ---------- ขั้นตอนหลัก ----------
// stage(name, fraction) ใช้รายงานความคืบหน้า
export async function imageTo3D(imageUrl, { resolution = 384, smooth = true }, stage) {
  stage("load", 0);
  await ensureSessions(p => stage("load", p));

  // ภาพ 512x512 -> [1,3,512,512] RGB 0..1
  stage("model", 0);
  const size = manifest.image_size;
  const img = await new Promise((res, rej) => { const i = new Image(); i.crossOrigin = "anonymous"; i.onload = () => res(i); i.onerror = () => rej(new Error("โหลดภาพไม่สำเร็จ")); i.src = imageUrl; });
  const cv = new OffscreenCanvas(size, size); const cx = cv.getContext("2d");
  cx.drawImage(img, 0, 0, size, size);
  const px = cx.getImageData(0, 0, size, size).data;
  const chw = new Float32Array(3 * size * size);
  for (let i = 0, n = size * size; i < n; i++) {
    chw[i] = px[4 * i] / 255; chw[n + i] = px[4 * i + 1] / 255; chw[2 * n + i] = px[4 * i + 2] / 255;
  }
  const encOut = await encSession.run({ [encSession.inputNames[0]]: new ort.Tensor("float32", chw, [1, 3, size, size]) });
  const codesT = encOut[encSession.outputNames[0]];
  const codes = new ort.Tensor("float32", await codesT.getData(), codesT.dims);
  codesT.dispose?.();
  stage("model", 1);

  // ความหนาแน่นบนกริด R^3 ทีละแผ่น + marching cubes ทีละชั้น
  const R = resolution, thr = manifest.threshold;
  const lin = new Float32Array(R);
  for (let i = 0; i < R; i++) lin[i] = -1 + (2 * i) / (R - 1);
  const zsT = new ort.Tensor("float32", lin, [R]);
  const S = Math.max(1, Math.floor(POINTS_PER_RUN / (R * R)));
  const Ry = S > 1 ? R : Math.max(1, Math.floor(POINTS_PER_RUN / R));

  const mc = new StreamingMC(R);
  const slab = new Float32Array(S * R * R);
  for (let x0 = 0; x0 < R; x0 += S) {
    const s = Math.min(S, R - x0);
    const xsT = new ort.Tensor("float32", lin.slice(x0, x0 + s), [s]);
    for (let y0 = 0; y0 < R; y0 += Ry) {
      const ry = Math.min(Ry, R - y0);
      const out = await fieldSession.run({ scene_codes: codes, xs: xsT, ys: new ort.Tensor("float32", lin.slice(y0, y0 + ry), [ry]), zs: zsT });
      const d = await out.density.getData();
      out.density.dispose?.();
      // d: [s, ry, R] -> slab[s][y][z]
      for (let a = 0; a < s; a++) for (let b = 0; b < ry; b++) {
        const src = (a * ry + b) * R, dst = (a * R + (y0 + b)) * R;
        for (let k = 0; k < R; k++) slab[dst + k] = d[src + k] - thr;
      }
    }
    for (let a = 0; a < s; a++) mc.pushSlice(slab.subarray(a * R * R, (a + 1) * R * R));
    stage("mesh", (x0 + s) / R);
    await tick();
  }
  const mesh = mc.finish();
  if (!mesh.indices.length) throw new Error("ไม่พบรูปทรงในภาพ ลองภาพอื่นหรือปรับขนาดวัตถุในกรอบ");

  stage("export", 0);
  await tick();
  const r = manifest.radius;
  const pos = mesh.positions;
  for (let i = 0; i < pos.length; i += 3) {
    // ดัชนีกริด -> พิกัดจริง (-r..r) แล้วหมุนให้ตั้งตรง (Rx -90°, Ry +90°): (x,y,z) -> (-y, z, -x)
    const x = (pos[i] / (R - 1)) * 2 * r - r, y = (pos[i + 1] / (R - 1)) * 2 * r - r, z = (pos[i + 2] / (R - 1)) * 2 * r - r;
    pos[i] = -y; pos[i + 1] = z; pos[i + 2] = -x;
  }
  orientOutward(mesh);
  if (smooth) taubin(mesh, 0.5, -0.53, 10);
  const normals = vertexNormals(mesh);
  const glb = writeGLB(mesh.positions, normals, mesh.indices);
  stage("export", 1);
  return { glb, vertices: mesh.positions.length / 3, faces: mesh.indices.length / 3, device: adapterInfo };
}

// ---------- Marching cubes แบบสตรีมทีละแผ่น (ใช้จุดยอดร่วมกัน) ----------
// มุมของลูกบาศก์ (Paul Bourke): dx,dy,dz
const CORNER = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
const EDGE = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];

class StreamingMC {
  constructor(R) {
    this.R = R; this.i = -1; this.prev = null;
    this.pos = new GrowF32(1 << 20); this.idx = new GrowU32(1 << 21);
    const n = R * R;
    // ดัชนีจุดยอดบนขอบ: Y/Z ในแผ่น (a = แผ่นล่าง, b = แผ่นบน), X ระหว่างแผ่น
    this.Ya = new Int32Array(n).fill(-1); this.Za = new Int32Array(n).fill(-1);
    this.Yb = new Int32Array(n).fill(-1); this.Zb = new Int32Array(n).fill(-1);
    this.X = new Int32Array(n).fill(-1);
  }
  pushSlice(slice) {
    const cur = slice.slice();
    if (this.prev) this.layer(this.prev, cur);
    this.prev = cur; this.i++;
  }
  vert(e, f, i, j, k) {
    // e: เลขขอบ, f: ค่าที่มุม 8 มุม
    const [c0, c1] = EDGE[e];
    const [ax, ay, az] = CORNER[c0], [bx, by, bz] = CORNER[c1];
    const R = this.R;
    let arr, slot;
    if (ax !== bx) { arr = this.X; slot = (j + ay) * R + (k + az); }
    else if (ay !== by) { arr = ax ? this.Yb : this.Ya; slot = j * R + (k + az); }
    else { arr = ax ? this.Zb : this.Za; slot = (j + ay) * R + k; }
    let v = arr[slot];
    if (v < 0) {
      const f0 = f[c0], f1 = f[c1];
      const t = f0 === f1 ? 0.5 : f0 / (f0 - f1);
      v = this.pos.length / 3;
      this.pos.push3(i + ax + t * (bx - ax), j + ay + t * (by - ay), k + az + t * (bz - az));
      arr[slot] = v;
    }
    return v;
  }
  layer(A, B) {
    const R = this.R, i = this.i, f = new Float32Array(8), ev = new Int32Array(12);
    for (let j = 0; j < R - 1; j++) {
      for (let k = 0; k < R - 1; k++) {
        const p = j * R + k;
        f[0] = A[p]; f[1] = B[p]; f[2] = B[p + R]; f[3] = A[p + R];
        f[4] = A[p + 1]; f[5] = B[p + 1]; f[6] = B[p + R + 1]; f[7] = A[p + R + 1];
        let ci = 0;
        for (let c = 0; c < 8; c++) if (f[c] < 0) ci |= 1 << c;
        const em = edgeTable[ci];
        if (!em) continue;
        for (let e = 0; e < 12; e++) if (em & (1 << e)) ev[e] = this.vert(e, f, i, j, k);
        const t = ci * 16;
        for (let q = 0; triTable[t + q] !== -1; q += 3) {
          this.idx.push3(ev[triTable[t + q]], ev[triTable[t + q + 1]], ev[triTable[t + q + 2]]);
        }
      }
    }
    // เลื่อนแผ่น: บน -> ล่าง
    [this.Ya, this.Yb] = [this.Yb, this.Ya]; [this.Za, this.Zb] = [this.Zb, this.Za];
    this.Yb.fill(-1); this.Zb.fill(-1); this.X.fill(-1);
  }
  finish() { return { positions: this.pos.array(), indices: this.idx.array() }; }
}

class GrowF32 {
  constructor(n) { this.a = new Float32Array(n); this.length = 0; }
  push3(x, y, z) {
    if (this.length + 3 > this.a.length) { const b = new Float32Array(this.a.length * 2); b.set(this.a); this.a = b; }
    this.a[this.length++] = x; this.a[this.length++] = y; this.a[this.length++] = z;
  }
  array() { return this.a.slice(0, this.length); }
}
class GrowU32 extends GrowF32 {
  constructor(n) { super(0); this.a = new Uint32Array(n); }
  push3(x, y, z) {
    if (this.length + 3 > this.a.length) { const b = new Uint32Array(this.a.length * 2); b.set(this.a); this.a = b; }
    this.a[this.length++] = x; this.a[this.length++] = y; this.a[this.length++] = z;
  }
}

// ---------- หลังประมวลผล ----------
function orientOutward({ positions: p, indices: t }) {
  // ปริมาตรมีเครื่องหมาย: ถ้าติดลบแปลว่าหน้าหันเข้าใน -> กลับทุกหน้า
  let vol = 0;
  for (let q = 0; q < t.length; q += 3) {
    const a = 3 * t[q], b = 3 * t[q + 1], c = 3 * t[q + 2];
    vol += p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1])
         - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c])
         + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c]);
  }
  if (vol < 0) for (let q = 0; q < t.length; q += 3) { const s = t[q + 1]; t[q + 1] = t[q + 2]; t[q + 2] = s; }
}

function taubin({ positions: p, indices: t }, lamb, nu, iters) {
  const n = p.length / 3;
  // รายชื่อเพื่อนบ้าน (CSR) ไม่ซ้ำ
  const deg = new Uint32Array(n + 1);
  for (let q = 0; q < t.length; q++) deg[t[q] + 1] += 2;
  for (let v = 0; v < n; v++) deg[v + 1] += deg[v];
  const nb = new Uint32Array(deg[n]); const fill = deg.slice(0, n);
  for (let q = 0; q < t.length; q += 3) {
    const a = t[q], b = t[q + 1], c = t[q + 2];
    nb[fill[a]++] = b; nb[fill[a]++] = c; nb[fill[b]++] = a; nb[fill[b]++] = c; nb[fill[c]++] = a; nb[fill[c]++] = b;
  }
  const tmp = new Float32Array(p.length);
  const step = (w) => {
    for (let v = 0; v < n; v++) {
      const s = deg[v], e = deg[v + 1];
      if (e === s) { tmp[3 * v] = p[3 * v]; tmp[3 * v + 1] = p[3 * v + 1]; tmp[3 * v + 2] = p[3 * v + 2]; continue; }
      let x = 0, y = 0, z = 0;
      for (let q = s; q < e; q++) { const u = 3 * nb[q]; x += p[u]; y += p[u + 1]; z += p[u + 2]; }
      const m = e - s;
      tmp[3 * v] = p[3 * v] + w * (x / m - p[3 * v]);
      tmp[3 * v + 1] = p[3 * v + 1] + w * (y / m - p[3 * v + 1]);
      tmp[3 * v + 2] = p[3 * v + 2] + w * (z / m - p[3 * v + 2]);
    }
    p.set(tmp);
  };
  for (let i = 0; i < iters; i++) { step(lamb); step(nu); }
}

function vertexNormals({ positions: p, indices: t }) {
  const nrm = new Float32Array(p.length);
  for (let q = 0; q < t.length; q += 3) {
    const a = 3 * t[q], b = 3 * t[q + 1], c = 3 * t[q + 2];
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const o of [a, b, c]) { nrm[o] += nx; nrm[o + 1] += ny; nrm[o + 2] += nz; }
  }
  for (let i = 0; i < nrm.length; i += 3) {
    const l = Math.hypot(nrm[i], nrm[i + 1], nrm[i + 2]) || 1;
    nrm[i] /= l; nrm[i + 1] /= l; nrm[i + 2] /= l;
  }
  return nrm;
}

// ---------- GLB ----------
function writeGLB(pos, nrm, idx) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pos.length; i += 3) for (let a = 0; a < 3; a++) {
    if (pos[i + a] < min[a]) min[a] = pos[i + a]; if (pos[i + a] > max[a]) max[a] = pos[i + a];
  }
  const nv = pos.length / 3;
  const bin = new Uint8Array(pos.byteLength + nrm.byteLength + idx.byteLength);
  bin.set(new Uint8Array(pos.buffer, pos.byteOffset, pos.byteLength), 0);
  bin.set(new Uint8Array(nrm.buffer, nrm.byteOffset, nrm.byteLength), pos.byteLength);
  bin.set(new Uint8Array(idx.buffer, idx.byteOffset, idx.byteLength), pos.byteLength + nrm.byteLength);
  const json = {
    asset: { version: "2.0", generator: "img23d" },
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.745, 0.737, 0.714, 1], metallicFactor: 0, roughnessFactor: 0.85 } }],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: pos.byteLength, target: 34962 },
      { buffer: 0, byteOffset: pos.byteLength, byteLength: nrm.byteLength, target: 34962 },
      { buffer: 0, byteOffset: pos.byteLength + nrm.byteLength, byteLength: idx.byteLength, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: nv, type: "VEC3", min, max },
      { bufferView: 1, componentType: 5126, count: nv, type: "VEC3" },
      { bufferView: 2, componentType: 5125, count: idx.length, type: "SCALAR" },
    ],
  };
  let js = new TextEncoder().encode(JSON.stringify(json));
  const jpad = (4 - (js.length % 4)) % 4;
  const jb = new Uint8Array(js.length + jpad).fill(0x20); jb.set(js);
  const total = 12 + 8 + jb.length + 8 + bin.byteLength;
  const out = new Uint8Array(total); const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
  dv.setUint32(12, jb.length, true); dv.setUint32(16, 0x4e4f534a, true); out.set(jb, 20);
  const o = 20 + jb.length;
  dv.setUint32(o, bin.byteLength, true); dv.setUint32(o + 4, 0x004e4942, true); out.set(bin, o + 8);
  return out;
}

export const _test = { StreamingMC, orientOutward, taubin, writeGLB, vertexNormals };
