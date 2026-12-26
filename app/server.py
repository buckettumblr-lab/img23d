import json
import os
import queue
import shutil
import threading
import time
import traceback
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import auth
import engine as eng

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR", os.path.join(BASE, "..", "data", "jobs"))
KEEP_JOBS = int(os.environ.get("KEEP_JOBS", 50))
MAX_MB = int(os.environ.get("MAX_UPLOAD_MB", 15))
ALLOWED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
os.makedirs(DATA, exist_ok=True)

app = FastAPI(title="Image to 3D", docs_url=None, redoc_url=None, openapi_url=None)
who = auth.Auth(os.path.join(DATA, "..", "auth.sqlite3"))
BASE_PATH = os.environ.get("BASE_PATH", "/img23d/")  # ที่อยู่บนเว็บ ใช้จำกัดขอบเขต cookie
OPEN = {"/api/login", "/api/logout", "/api/session", "/api/health"}


def _down():
    return JSONResponse({"detail": "ติดต่อระบบบัญชี somelab ไม่ได้ ลองใหม่อีกครั้ง"}, 503)


@app.middleware("http")
async def gate(request: Request, call_next):
    """หน้าเว็บกับ API ต้องล็อกอินก่อน ไฟล์ประกอบหน้าเว็บเปิดได้"""
    path = request.url.path
    if request.method not in ("GET", "HEAD"):
        o = request.headers.get("origin", "")
        if o.split("://", 1)[-1] != request.headers.get("host", ""):
            return JSONResponse({"detail": "คำขอไม่ถูกต้อง"}, 403)
    page = path in ("/", "/index.html")
    if page or path.startswith("/models/") or (path.startswith("/api/") and path not in OPEN):
        import anyio
        try:
            request.state.user = await anyio.to_thread.run_sync(who.user, request.cookies)
        except auth.HubDown as e:
            print("somelab:", e, flush=True)
            if not page:
                return _down()
            request.state.user = None
        if not request.state.user:
            if page:
                return FileResponse(os.path.join(BASE, "static", "login.html"), headers={"Cache-Control": "no-store"})
            return JSONResponse({"detail": "ต้องเข้าสู่ระบบก่อน"}, 401)
    return await call_next(request)


@app.middleware("http")
async def isolation_headers(request: Request, call_next):
    # ให้เบราว์เซอร์ใช้ WebAssembly หลายเธรดได้ (ONNX Runtime Web)
    resp = await call_next(request)
    resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    resp.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
    if resp.headers.get("Cache-Control") == "no-store":  # หน้าล็อกอิน
        return resp
    if request.url.path in ("/", "/index.html") or request.url.path.endswith(".js") and "/vendor/" not in request.url.path:
        resp.headers["Cache-Control"] = "no-cache"
    if request.url.path.startswith("/vendor/"):
        resp.headers["Cache-Control"] = "public, max-age=86400"
    if request.url.path.startswith("/models/") and resp.status_code < 400:
        resp.headers["Cache-Control"] = "private, max-age=86400"
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "private, no-store"
    return resp


jobs: dict = {}
q: "queue.Queue[str]" = queue.Queue()
state = {"engine": None, "engine_error": None, "avg_seconds": 90.0, "rembg": None}
lock = threading.Lock()
prep_lock = threading.Lock()


def _meta_path(jid):
    return os.path.join(DATA, jid, "meta.json")


def _save(job):
    with open(_meta_path(job["id"]), "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False)


def _load_existing():
    for jid in os.listdir(DATA):
        try:
            with open(_meta_path(jid), encoding="utf-8") as f:
                job = json.load(f)
            if job["status"] in ("queued", "running", "client"):
                job.update(status="error", error="เซิร์ฟเวอร์รีสตาร์ตระหว่างประมวลผล")
                _save(job)
            jobs[jid] = job
        except Exception:
            continue


def _cleanup():
    # เก็บ KEEP_JOBS งานล่าสุดของแต่ละคน งานของคนหนึ่งจึงไม่ดันงานของอีกคนหาย
    by = {}
    for j in sorted((j for j in jobs.values() if j["status"] in ("done", "error")), key=lambda j: j["created"]):
        by.setdefault(j.get("owner"), []).append(j)
    for done in by.values():
        for job in done[:-KEEP_JOBS] if len(done) > KEEP_JOBS else []:
            shutil.rmtree(os.path.join(DATA, job["id"]), ignore_errors=True)
            jobs.pop(job["id"], None)


def worker():
    try:
        state["engine"] = eng.load_engine()
    except Exception as e:
        state["engine_error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        return
    while True:
        jid = q.get()
        job = jobs[jid]
        out = os.path.join(DATA, jid)
        t0 = time.time()

        def progress(stage):
            job.update(status="running", stage=stage, started=job.get("started") or t0)
            _save(job)

        try:
            mesh = state["engine"].run(
                os.path.join(out, job["input"]), out,
                remove_bg=job["remove_bg"], resolution=job["resolution"],
                fg_ratio=job["fg_ratio"], color=False,
                smooth=job.get("smooth", False), progress=progress,
            )
            progress("export")
            job.update(eng.export(mesh, out))
            job.update(status="done", stage="done")
        except Exception as e:
            traceback.print_exc()
            job.update(status="error", error=str(e) or type(e).__name__)
        job["seconds"] = round(time.time() - t0, 1)
        if job["status"] == "done":
            state["avg_seconds"] = 0.7 * state["avg_seconds"] + 0.3 * job["seconds"]
        _save(job)
        with lock:
            _cleanup()


def _mine(request, job):
    """งานเก่าก่อนมีล็อกอินไม่มีเจ้าของ ให้ผู้ดูแล somelab เห็นคนเดียว"""
    u = request.state.user
    return job is not None and (job.get("owner") == u["id"] if job.get("owner") is not None else u["role"] == "admin")


def _job(request, jid):
    job = jobs.get(jid)
    if not _mine(request, job):
        raise HTTPException(404, "ไม่พบงานนี้")
    return job


def _public(job):
    j = {k: v for k, v in job.items() if k != "owner"}
    if j["status"] == "queued":
        ahead = [x for x in jobs.values() if x["status"] in ("queued", "running") and x["created"] < j["created"]]
        j["position"] = len(ahead)
    j["estimate"] = round(state["avg_seconds"])
    return j


def _cookie(resp, request, name, val, age):
    https = request.headers.get("x-forwarded-proto") == "https" or '"https"' in request.headers.get("cf-visitor", "")
    resp.set_cookie(name, val, max_age=age, path=BASE_PATH, httponly=True, samesite="lax", secure=https)


def _ip(request):
    ip = request.headers.get("x-forwarded-for", "").split(",")[-1].strip() or (request.client.host if request.client else "")
    return request.headers.get("cf-connecting-ip", ip) if ip in ("127.0.0.1", "::1") else ip


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/session")
def session(request: Request):
    """user = คนที่ใช้อยู่, hub = คนที่ล็อกอิน somelab อยู่และกดเข้าต่อได้"""
    try:
        u = who.user(request.cookies)
        h = None if u else who.from_hub(request.cookies)
    except auth.HubDown:
        return _down()
    return {"user": u and {"name": u["name"]}, "hub": h and {"name": h["name"]}}


@app.post("/api/login")
def do_login(request: Request, who_: str = Form("", alias="who"), password: str = Form(""), hub: bool = Form(False)):
    try:
        if hub:
            u = who.from_hub(request.cookies)
            if not u:
                raise HTTPException(401, "ออกจาก somelab ไปแล้ว ใส่ชื่อกับรหัสผ่านแทน")
            resp = JSONResponse({"ok": True})
        else:
            if len(who_) > 190 or len(password) > 128:
                raise HTTPException(401, "ชื่อผู้ใช้ อีเมล หรือรหัสผ่านไม่ถูกต้อง")
            tok, u = who.login(who_, password, _ip(request))
            who.logout(request.cookies)
            resp = JSONResponse({"ok": True})
            _cookie(resp, request, auth.SID, tok, auth.DAYS * 86400)
    except auth.Denied as e:
        raise HTTPException(e.code, e.msg)
    except auth.HubDown as e:
        print("somelab:", e, flush=True)
        return _down()
    _cookie(resp, request, auth.OUT, "", 0)
    return resp


@app.post("/api/logout")
def do_logout(request: Request):
    who.logout(request.cookies)
    resp = JSONResponse({"ok": True})
    _cookie(resp, request, auth.SID, "", 0)
    _cookie(resp, request, auth.OUT, "1", auth.DAYS * 86400)  # กันเข้าเองอีกทันทีเพราะยังล็อกอิน somelab อยู่
    return resp


@app.get("/api/status")
def status():
    return {
        "engine": state["engine"].name if state["engine"] else None,
        "ready": state["engine"] is not None,
        "error": state["engine_error"],
        "queue": sum(1 for j in jobs.values() if j["status"] in ("queued", "running")),
        "estimate": round(state["avg_seconds"]),
    }


@app.post("/api/jobs")
async def create_job(
    request: Request,
    image: UploadFile = File(...),
    remove_bg: bool = Form(True),
    resolution: int = Form(256),
    fg_ratio: float = Form(0.85),
    smooth: bool = Form(True),
):
    ext = os.path.splitext(image.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, "รองรับเฉพาะไฟล์ JPG, PNG, WEBP, BMP")
    data = await image.read()
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(400, f"ไฟล์ใหญ่เกิน {MAX_MB} MB")
    if not 64 <= resolution <= 512:
        raise HTTPException(400, "ความละเอียดไม่ถูกต้อง")
    jid = uuid.uuid4().hex[:12]
    os.makedirs(os.path.join(DATA, jid))
    with open(os.path.join(DATA, jid, "input" + ext), "wb") as f:
        f.write(data)
    job = {
        "id": jid, "name": image.filename, "input": "input" + ext, "status": "queued", "stage": "queued",
        "created": time.time(), "remove_bg": remove_bg, "resolution": resolution,
        "fg_ratio": min(max(fg_ratio, 0.5), 0.95), "color": False, "smooth": smooth,
        "owner": request.state.user["id"],
    }
    jobs[jid] = job
    _save(job)
    q.put(jid)
    return _public(job)


@app.get("/api/jobs")
def list_jobs(request: Request):
    return [_public(j) for j in sorted((j for j in jobs.values() if _mine(request, j)), key=lambda j: -j["created"])[:30]]


@app.get("/api/jobs/{jid}")
def get_job(request: Request, jid: str):
    return _public(_job(request, jid))


@app.delete("/api/jobs/{jid}")
def delete_job(request: Request, jid: str):
    job = _job(request, jid)
    if job["status"] in ("queued", "running"):
        raise HTTPException(400, "งานนี้ยังประมวลผลอยู่")
    shutil.rmtree(os.path.join(DATA, jid), ignore_errors=True)
    jobs.pop(jid, None)
    return {"ok": True}


async def _new_job(image, extra):
    ext = os.path.splitext(image.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, "รองรับเฉพาะไฟล์ JPG, PNG, WEBP, BMP")
    data = await image.read()
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(400, f"ไฟล์ใหญ่เกิน {MAX_MB} MB")
    jid = uuid.uuid4().hex[:12]
    os.makedirs(os.path.join(DATA, jid))
    with open(os.path.join(DATA, jid, "input" + ext), "wb") as f:
        f.write(data)
    job = {"id": jid, "name": image.filename, "input": "input" + ext, "created": time.time(), **extra}
    jobs[jid] = job
    return job


def _rembg_session():
    eng_obj = state["engine"]
    if getattr(eng_obj, "rembg_session", None) is not None:
        return eng_obj.rembg_session
    if state["rembg"] is None:
        import rembg
        state["rembg"] = rembg.new_session()
    return state["rembg"]


@app.post("/api/prepare")
async def prepare(
    request: Request,
    image: UploadFile = File(...),
    remove_bg: bool = Form(True),
    fg_ratio: float = Form(0.85),
    resolution: int = Form(384),
    smooth: bool = Form(True),
    model: str = Form("hy3d"),
):
    """เตรียมภาพบนเซิร์ฟเวอร์ (ตัดพื้นหลัง) แล้วให้ GPU ของเครื่องผู้ใช้สร้างโมเดลต่อ"""
    if not 64 <= resolution <= 520:
        raise HTTPException(400, "ความละเอียดไม่ถูกต้อง")
    if model not in ("hy3d", "triposr"):
        raise HTTPException(400, "โมเดลไม่ถูกต้อง")
    job = await _new_job(image, {
        "status": "client", "model": model, "stage": "preprocess", "device": "client", "remove_bg": remove_bg,
        "resolution": resolution, "fg_ratio": min(max(fg_ratio, 0.5), 0.95), "smooth": smooth, "color": False,
        "owner": request.state.user["id"],
    })
    out = os.path.join(DATA, job["id"])

    def work():
        from PIL import Image
        with prep_lock:
            sess = _rembg_session() if remove_bg else None
            hy = model == "hy3d"
            img = eng._prepare(Image.open(os.path.join(out, job["input"])), remove_bg, job["fg_ratio"], sess,
                               bg=1.0 if hy else 0.5)
        size = 1022 if hy else 512
        img.convert("RGB").resize((size, size), Image.LANCZOS).save(os.path.join(out, "processed.png"))

    import anyio
    try:
        await anyio.to_thread.run_sync(work)
    except Exception as e:
        job.update(status="error", error=str(e) or type(e).__name__)
        _save(job)
        raise HTTPException(400, job["error"])
    job.update(stage="load", started=time.time())
    _save(job)
    return _public(job)


@app.post("/api/jobs/{jid}/result")
async def upload_result(request: Request, jid: str, model: UploadFile = File(...), seconds: float = Form(0), gpu: str = Form("")):
    job = _job(request, jid)
    if job["status"] != "client":
        raise HTTPException(404, "ไม่พบงานที่รอผลจากเครื่องผู้ใช้")
    out = os.path.join(DATA, jid)
    with open(os.path.join(out, "model.glb"), "wb") as f:
        f.write(await model.read())

    def convert():
        import trimesh
        m = trimesh.load(os.path.join(out, "model.glb"), force="mesh")
        m.export(os.path.join(out, "model.obj"))
        return {"vertices": int(len(m.vertices)), "faces": int(len(m.faces))}

    import anyio
    try:
        job.update(await anyio.to_thread.run_sync(convert))
    except Exception as e:
        job.update(status="error", error=f"ไฟล์โมเดลเสียหาย: {e}")
        _save(job)
        raise HTTPException(400, job["error"])
    job.update(status="done", stage="done", seconds=round(seconds, 1), gpu=gpu[:120])
    _save(job)
    with lock:
        _cleanup()
    return _public(job)


@app.post("/api/jobs/{jid}/fail")
async def client_fail(request: Request, jid: str, error: str = Form("")):
    job = _job(request, jid)
    if job["status"] == "client":
        job.update(status="error", error=("GPU เครื่องผู้ใช้: " + error)[:500])
        _save(job)
    return {"ok": True}


FILES = {"model.glb": "model/gltf-binary", "model.obj": "text/plain", "processed.png": "image/png"}


@app.get("/api/jobs/{jid}/{fname}")
def get_file(request: Request, jid: str, fname: str):
    job = _job(request, jid)
    if fname not in FILES:
        raise HTTPException(404)
    path = os.path.join(DATA, jid, fname)
    if not os.path.exists(path):
        raise HTTPException(404)
    base = os.path.splitext(job.get("name") or "model")[0]
    dl = fname.startswith("model") and fname
    return FileResponse(path, media_type=FILES[fname], filename=f"{base}{os.path.splitext(fname)[1]}" if dl else None)


_load_existing()
threading.Thread(target=worker, daemon=True).start()
app.mount("/", StaticFiles(directory=os.path.join(BASE, "static"), html=True), name="static")
