// ภาพ -> โมเดล 3 มิติคุณภาพสูง ด้วย Hunyuan3D-2mini-Turbo บน GPU ของเครื่องผู้ใช้ (WebGPU)
// ไฟล์โมเดล ONNX: creador/hunyuan3d-2mini-turbo-onnx (ดาวน์โหลดมาไว้บนเซิร์ฟเวอร์ด้วย tools/fetch_hy3d.py)
import { _test as mesh3d } from "./gpu3d.js";

const { StreamingMC, orientOutward, taubin, writeGLB, vertexNormals } = mesh3d;
const ORT_DIR = new URL("vendor/ort/", import.meta.url).href;
const MODEL_DIR = new URL("models/hy3d/", import.meta.url).href;
const CACHE = "img23d-hy3d";

// ค่าตามการ์ดโมเดล
const IMG = 1022, L = 3072, GUIDANCE = 5.0, BOUND = 1.01;
const SIGMAS = [0, 199 / 999, 399 / 999, 599 / 999, 799 / 999, 1];

let ort = null, manifest = null, adapterInfo = null;
const tick = () => new Promise(r => setTimeout(r, 0));

export async function checkGPU({ requireF16 = true } = {}) {
  if (!window.isSecureContext) return { ok: false, reason: "ต้องเปิดผ่าน HTTPS (หรือ localhost) จึงจะใช้ GPU ได้" };
  if (!navigator.gpu) return { ok: false, reason: "เบราว์เซอร์นี้ไม่รองรับ WebGPU (ใช้ Chrome/Edge รุ่นใหม่)" };
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); } catch { /* */ }
  if (!adapter) return { ok: false, reason: "ไม่พบ GPU ที่ใช้ได้ในเครื่องนี้" };
  if (requireF16 && !adapter.features.has("shader-f16")) return { ok: false, reason: "GPU นี้ไม่รองรับ fp16 (shader-f16) ซึ่งโมเดล Hunyuan3D ต้องใช้" };
  const i = adapter.info || {};
  adapterInfo = [i.vendor, i.architecture, i.description].filter(Boolean).join(" ") || "GPU";
  try {
    const r = await fetch(MODEL_DIR + "manifest.json", { cache: "no-store" });
    if (!r.ok) throw 0;
    manifest = await r.json();
  } catch { return { ok: false, reason: "เซิร์ฟเวอร์ยังไม่มีไฟล์โมเดล Hunyuan3D (รัน install.sh)" }; }
  const totalGB = Object.values(manifest.sizes || {}).reduce((a, b) => a + b, 0) / 1e9;
  return { ok: true, name: adapterInfo, totalGB };
}

export async function isCached() {
  if (!manifest) return false;
  try {
    const c = await caches.open(CACHE);
    for (const f of Object.keys(manifest.sizes)) if (!(await c.match(MODEL_DIR + f + "?v=" + manifest.version))) return false;
    return true;
  } catch { return false; }
}

async function fetchCached(file, onBytes) {
  const url = MODEL_DIR + file, key = url + "?v=" + manifest.version;
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* */ }
  if (cache) {
    const hit = await cache.match(key);
    if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); onBytes(b.length); return b; }
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error("ดาวน์โหลดไฟล์โมเดลไม่สำเร็จ: " + file);
  const total = +r.headers.get("content-length") || manifest.sizes[file] || 0;
  const buf = new Uint8Array(total);
  const reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, got); got += value.length; onBytes(value.length);
  }
  const out = got === buf.length ? buf : buf.slice(0, got);
  if (cache) {
    try {
      for (const req of await cache.keys()) if (req.url.startsWith(url + "?v=") && req.url !== key) await cache.delete(req);
      await cache.put(key, new Response(out));
    } catch { /* พื้นที่ไม่พอ: ใช้ต่อได้แต่ครั้งหน้าต้องโหลดใหม่ */ }
  }
  return out;
}

async function initOrt() {
  if (ort) return;
  ort = await import(ORT_DIR + "ort.webgpu.bundle.min.mjs");
  ort.env.wasm.wasmPaths = ORT_DIR;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
}

// โหลดกราฟ + ไฟล์น้ำหนัก (.data ถ้ามี) แล้วสร้าง session
async function session(key, onBytes, extra = {}) {
  const file = manifest[key];
  const graph = await fetchCached(file, onBytes);
  const ext = [];
  for (const d of manifest.data[file] || []) ext.push({ path: d, data: await fetchCached(d, onBytes) });
  return ort.InferenceSession.create(graph, {
    executionProviders: ["webgpu"], graphOptimizationLevel: "all",
    ...(ext.length ? { externalData: ext } : {}), ...extra,
  });
}

function randn(n, seed) {
  // mulberry32 + Box-Muller
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296; };
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(rnd())), th = 2 * Math.PI * rnd();
    out[i] = r * Math.cos(th); if (i + 1 < n) out[i + 1] = r * Math.sin(th);
  }
  return out;
}

async function loadImage(url) {
  const img = await new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error("โหลดภาพไม่สำเร็จ")); i.src = url; });
  const cx = new OffscreenCanvas(IMG, IMG).getContext("2d");
  cx.fillStyle = "#fff"; cx.fillRect(0, 0, IMG, IMG);
  cx.drawImage(img, 0, 0, IMG, IMG);
  const px = cx.getImageData(0, 0, IMG, IMG).data, n = IMG * IMG, chw = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { chw[i] = px[4 * i] / 255; chw[n + i] = px[4 * i + 1] / 255; chw[2 * n + i] = px[4 * i + 2] / 255; }
  return chw;
}

// ---------- ขั้นตอนหลัก ----------
// opts.coarse: จำนวนช่องหยาบต่อแกน (กริดละเอียด = 4*coarse+1 จุด เช่น 128 -> 513)
export async function hy3dTo3D(imageUrl, { coarse = 96, smooth = true, seed = (Math.random() * 2 ** 31) | 0, batch = 16384 } = {}, stage) {
  if (!manifest) { const c = await checkGPU(); if (!c.ok) throw new Error(c.reason); }
  await initOrt();
  const total = Object.values(manifest.sizes).reduce((a, b) => a + b, 0);
  let loaded = 0;
  const onBytes = n => { loaded += n; stage("load", Math.min(1, loaded / total)); };

  // 1) ภาพ -> เงื่อนไข (DINOv2)
  stage("load", 0);
  const chw = await loadImage(imageUrl);
  let s = await session("conditioner", onBytes);
  stage("cond", 0);
  const condOut = await s.run({ image: new ort.Tensor("float32", chw, [1, 3, IMG, IMG]) });
  const condT = condOut.cond || condOut[s.outputNames[0]];
  const cond = new ort.Tensor(condT.type, await condT.getData(), condT.dims);
  await s.release();

  // 2) DiT 5 ขั้น (flow matching แบบ turbo)
  s = await session("dit", onBytes);
  stage("dit", 0);
  const x = randn(L * 64, seed);
  const g = new ort.Tensor("float32", new Float32Array([GUIDANCE]), [1]);
  for (let i = 0; i < SIGMAS.length - 1; i++) {
    const o = await s.run({ x: new ort.Tensor("float32", x, [1, L, 64]), t: new ort.Tensor("float32", new Float32Array([SIGMAS[i]]), [1]), cond, guidance: g });
    const v = await (o.v || o[s.outputNames[0]]).getData();
    const d = SIGMAS[i + 1] - SIGMAS[i];
    for (let k = 0; k < x.length; k++) x[k] += d * v[k];
    stage("dit", (i + 1) / (SIGMAS.length - 1));
  }
  await s.release();
  for (let k = 0; k < x.length; k++) if (!Number.isFinite(x[k])) throw new Error("ผลคำนวณผิดพลาด (NaN) — GPU อาจไม่รองรับ fp16");

  // 3) ShapeVAE: latents -> k,v (เก็บไว้บน GPU) แล้วถามค่าความทึบทีละชุดจุด
  stage("vae", 0);
  const kvS = await session("vae_kv", onBytes, { preferredOutputLocation: "gpu-buffer" });
  const kv = await kvS.run({ latents: new ort.Tensor("float32", x, [1, L, 64]) });
  const qS = await session("vae_query", onBytes);
  let B = batch;
  const query = async (pts) => {
    const n = pts.length / 3, out = new Float32Array(n);
    for (let o = 0; o < n;) {
      const m = Math.min(B, n - o);
      try {
        const r = await qS.run({ points: new ort.Tensor("float32", pts.subarray(3 * o, 3 * (o + m)), [1, m, 3]), k: kv.k, v: kv.v });
        out.set(await r.logits.getData(), o); r.logits.dispose?.();
        o += m;
      } catch (e) {
        if (B <= 1024) throw e;
        B >>= 1; // หน่วยความจำ GPU ไม่พอ ลดขนาดชุด
      }
    }
    return out;
  };

  try {
    return await extract(query, coarse, smooth, stage);
  } finally {
    kv.k.dispose?.(); kv.v.dispose?.();
    await kvS.release(); await qS.release();
  }
}

// ---------- สร้างพื้นผิวแบบหยาบ -> ละเอียด (เหมือน FlashVDM) ----------
async function extract(query, C, smooth, stage) {
  const N = 4 * C + 1, Cp = C + 1;
  const coord = i => -BOUND + (2 * BOUND * i) / (N - 1);

  // 3.1 กริดหยาบ (ทุก 4 จุด)
  const cg = new Float32Array(Cp * Cp * Cp);
  const slab = new Float32Array(Cp * Cp * 3);
  for (let a = 0; a < Cp; a++) {
    let q = 0;
    for (let b = 0; b < Cp; b++) for (let c = 0; c < Cp; c++) { slab[q++] = coord(4 * a); slab[q++] = coord(4 * b); slab[q++] = coord(4 * c); }
    cg.set(await query(slab), a * Cp * Cp);
    stage("vae", (a + 1) / Cp);
  }

  // 3.2 ช่องที่ผิวผ่าน (เครื่องหมายเปลี่ยน) + ขยาย 1 ช่อง
  const act0 = new Uint8Array(C * C * C);
  const at = (a, b, c) => cg[(a * Cp + b) * Cp + c];
  for (let a = 0; a < C; a++) for (let b = 0; b < C; b++) for (let c = 0; c < C; c++) {
    let pos = false, neg = false;
    for (let d = 0; d < 8; d++) { const v = at(a + (d & 1), b + ((d >> 1) & 1), c + (d >> 2)); if (v > 0) pos = true; else neg = true; }
    if (pos && neg) act0[(a * C + b) * C + c] = 1;
  }
  const act = new Uint8Array(C * C * C);
  for (let a = 0; a < C; a++) for (let b = 0; b < C; b++) for (let c = 0; c < C; c++) {
    if (!act0[(a * C + b) * C + c]) continue;
    for (let da = -1; da <= 1; da++) for (let db = -1; db <= 1; db++) for (let dc = -1; dc <= 1; dc++) {
      const A = a + da, Bb = b + db, Cc = c + dc;
      if (A >= 0 && A < C && Bb >= 0 && Bb < C && Cc >= 0 && Cc < C) act[(A * C + Bb) * C + Cc] = 1;
    }
  }
  if (!act0.some(Boolean)) throw new Error("ไม่พบรูปทรงในภาพ ลองภาพอื่น หรือปรับขนาดวัตถุในกรอบ");

  // 3.3 ไล่ทีละแผ่นตามแกน x: ค่าตั้งต้นจากกริดหยาบ (trilinear) แล้วแทนด้วยค่าจริงในช่องที่ผิวผ่าน
  stage("mesh", 0);
  const mc = new StreamingMC(N);
  const sl = new Float32Array(N * N), mask = new Uint8Array(N * N);
  const pts = new Float32Array(N * N * 3), idx = new Int32Array(N * N);
  for (let i = 0; i < N; i++) {
    const a0 = Math.min(C - 1, i >> 2), t = (i - 4 * a0) / 4;
    // trilinear จากกริดหยาบ
    for (let j = 0; j < N; j++) {
      const b0 = Math.min(C - 1, j >> 2), u = (j - 4 * b0) / 4;
      for (let k = 0; k < N; k++) {
        const c0 = Math.min(C - 1, k >> 2), w = (k - 4 * c0) / 4;
        const v00 = at(a0, b0, c0) * (1 - w) + at(a0, b0, c0 + 1) * w, v01 = at(a0, b0 + 1, c0) * (1 - w) + at(a0, b0 + 1, c0 + 1) * w;
        const v10 = at(a0 + 1, b0, c0) * (1 - w) + at(a0 + 1, b0, c0 + 1) * w, v11 = at(a0 + 1, b0 + 1, c0) * (1 - w) + at(a0 + 1, b0 + 1, c0 + 1) * w;
        sl[j * N + k] = (v00 * (1 - u) + v01 * u) * (1 - t) + (v10 * (1 - u) + v11 * u) * t;
      }
    }
    // จุดที่ต้องคำนวณจริง: อยู่ในช่องที่ active ซึ่งแตะแผ่นนี้
    mask.fill(0);
    const layers = (i % 4 === 0) ? [i / 4 - 1, i / 4] : [i >> 2];
    for (const a of layers) {
      if (a < 0 || a >= C) continue;
      for (let b = 0; b < C; b++) for (let c = 0; c < C; c++) {
        if (!act[(a * C + b) * C + c]) continue;
        for (let j = 4 * b; j <= 4 * b + 4; j++) mask.fill(1, j * N + 4 * c, j * N + 4 * c + 5);
      }
    }
    let n = 0;
    const x = coord(i);
    for (let p = 0; p < N * N; p++) if (mask[p]) { const j = (p / N) | 0, k = p - j * N; pts[3 * n] = x; pts[3 * n + 1] = coord(j); pts[3 * n + 2] = coord(k); idx[n++] = p; }
    if (n) { const v = await query(pts.subarray(0, 3 * n)); for (let q = 0; q < n; q++) sl[idx[q]] = v[q]; }
    for (let p = 0; p < N * N; p++) sl[p] = -sl[p]; // บวก = ข้างใน -> ให้ข้างในติดลบ
    mc.pushSlice(sl);
    stage("mesh", (i + 1) / N);
    if (!n) await tick();
  }

  stage("export", 0);
  await tick();
  const m = mc.finish();
  if (!m.indices.length) throw new Error("ไม่พบรูปทรงในภาพ");
  const p = m.positions;
  for (let q = 0; q < p.length; q++) p[q] = coord(p[q]);
  orientOutward(m);
  if (smooth) taubin(m, 0.5, -0.53, 3);
  const glb = writeGLB(m.positions, vertexNormals(m), m.indices);
  stage("export", 1);
  return { glb, vertices: p.length / 3, faces: m.indices.length / 3, device: adapterInfo };
}

export const _hy3dTest = { extract };
