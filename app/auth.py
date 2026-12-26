"""เข้าใช้ด้วยบัญชี somelab

เข้าได้ 2 ทาง
1. ล็อกอินที่ somelab อยู่แล้วและมีสิทธิ์ img23d: เข้าได้เลย (ออกจาก somelab ก็หลุดจากที่นี่)
2. ล็อกอินที่หน้านี้ด้วยชื่อและรหัสผ่านเดียวกัน: เข้าเฉพาะ img23d

ไม่เก็บรหัสผ่าน เก็บเฉพาะเลขบัญชีกับ stamp ที่ somelab ให้มา และถาม somelab ซ้ำทุก 5 นาที
"""
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.request

APP = "img23d"
HUB = os.environ.get("SOMELAB_API", "http://127.0.0.1/somelab/api.php")
KEY_FILE = os.environ.get("SOMELAB_KEY", "/etc/somelab-keys/" + APP)
RECHECK = float(os.environ.get("RECHECK", 300))   # ล็อกอินที่หน้านี้: ถามสิทธิ์ซ้ำทุกกี่วินาที
HUB_CACHE = float(os.environ.get("HUB_CACHE", 30))  # เข้าผ่าน somelab: จำคำตอบไว้กี่วินาที
DAYS = 90
SID, OUT = "img23d_sid", "img23d_out"

_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
_lock = threading.Lock()
_hub: dict = {}


class HubDown(Exception):
    """ติดต่อ somelab ไม่ได้ (ไม่ได้แปลว่าไม่มีสิทธิ์)"""


class Denied(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


def _sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


class Auth:
    def __init__(self, path):
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        os.chmod(path, 0o600)
        self.db.execute("""CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, uid INTEGER NOT NULL, stamp TEXT NOT NULL,
            user TEXT NOT NULL, checked REAL NOT NULL, expires REAL NOT NULL)""")

    def _q(self, sql, args=()):
        with _lock:
            return self.db.execute(sql, args).fetchall()

    # ---------- ถาม somelab ----------
    @staticmethod
    def _post(action, data):
        try:
            with open(KEY_FILE, encoding="ascii") as f:
                key = f.read().strip()
        except OSError:
            raise HubDown("อ่าน key ไม่ได้")
        req = urllib.request.Request(f"{HUB}?a={action}", json.dumps({"app": APP, **data}).encode(),
                                     {"Content-Type": "application/json", "X-Somelab-Key": key})
        try:
            with _open(req, timeout=10) as r:
                return json.loads(r.read(65536))
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read(65536))["error"]
            except (ValueError, KeyError, TypeError):
                raise HubDown(str(e))
            if e.code in (401, 403, 429) and msg != "ไม่อนุญาต":
                raise Denied(e.code, msg)
            raise HubDown(msg)
        except (OSError, ValueError) as e:
            raise HubDown(str(e))

    def from_hub(self, cookies):
        """คนที่ล็อกอิน somelab อยู่และมีสิทธิ์ img23d หรือ None"""
        t = cookies.get("somelab_sid", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", t):
            return None
        k, now = _sha(t), time.time()
        hit = _hub.get(k)
        if hit and now - hit[0] < HUB_CACHE:
            return hit[1]
        try:
            with _open(urllib.request.Request(f"{HUB}?a=me&app={APP}", headers={"Cookie": "somelab_sid=" + t}), timeout=5) as r:
                d = json.loads(r.read(65536))
            u = d["user"] if d["access"] is True else None
        except (OSError, ValueError, KeyError, TypeError) as e:
            if hit and now - hit[0] < RECHECK:  # somelab สะดุดสั้นๆ ไม่ตัดงานที่ทำอยู่
                return hit[1]
            raise HubDown(str(e))
        if len(_hub) > 500:
            _hub.clear()
        _hub[k] = (now, u)
        return u

    # ---------- ล็อกอินที่หน้านี้ ----------
    def login(self, who, password, ip):
        d = self._post("verify", {"who": who, "password": password, "ip": ip})
        tok, now = secrets.token_urlsafe(32), time.time()
        self._q("DELETE FROM sessions WHERE expires < ?", (now,))
        self._q("INSERT INTO sessions VALUES(?,?,?,?,?,?)",
                (_sha(tok), d["user"]["id"], d["stamp"], json.dumps(d["user"], ensure_ascii=False), now, now + DAYS * 86400))
        return tok, d["user"]

    def own(self, cookies):
        t = cookies.get(SID, "")
        if not t:
            return None
        k, now = _sha(t), time.time()
        row = self._q("SELECT uid, stamp, user, checked FROM sessions WHERE token=? AND expires>?", (k, now))
        if not row:
            return None
        uid, stamp, user, checked = row[0]
        if now - checked < RECHECK:
            return json.loads(user)
        try:
            d = self._post("check", {"id": uid, "stamp": stamp})
        except HubDown:
            if now - checked < 3600:  # somelab ล่มไม่เกิน 1 ชั่วโมง ยังใช้ต่อได้
                return json.loads(user)
            raise
        if not d.get("ok"):
            self._q("DELETE FROM sessions WHERE token=?", (k,))
            return None
        self._q("UPDATE sessions SET checked=?, expires=?, user=? WHERE token=?",
                (now, now + DAYS * 86400, json.dumps(d["user"], ensure_ascii=False), k))
        return d["user"]

    def user(self, cookies):
        return self.own(cookies) or (None if cookies.get(OUT) else self.from_hub(cookies))

    def logout(self, cookies):
        if cookies.get(SID):
            self._q("DELETE FROM sessions WHERE token=?", (_sha(cookies[SID]),))
