#!/usr/bin/env python3
"""ทดสอบการเข้าใช้และการแยกงานรายคน: python3 tests/test_auth.py (somelab จำลอง engine จำลอง)"""
import http.client, http.server, io, json, os, subprocess, sys, tempfile, threading, time, uuid
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HUBP, PORT = 18401, 18402
U = {1: {'id': 1, 'name': 'ผู้ดูแล', 'role': 'admin'}, 2: {'id': 2, 'name': 'น้อย', 'role': 'user'}, 3: {'id': 3, 'name': 'เก่ง', 'role': 'user'}}
SID = {'a' * 43: 1, 'b' * 43: 2, 'z' * 43: 9}; stamp = {1: 's1', 2: 's2', 3: 's3'}; up = [True]; seen = []


class Hub(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def out(self, d, code=200): self.send_response(code); self.end_headers(); self.wfile.write(json.dumps(d).encode())

    def do_GET(self):
        if not up[0]: return self.out({'error': 'x'}, 503)
        i = SID.get(self.headers.get('Cookie', '').partition('somelab_sid=')[2]); self.out({'user': U.get(i) or (i and {'id': i, 'name': 'x', 'role': 'user'}), 'access': i in U})

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if not up[0]: return self.out({'error': 'x'}, 503)
        if self.headers.get('X-Somelab-Key') != 'k' * 64: return self.out({'error': 'ไม่อนุญาต'}, 403)
        if self.path.endswith('check'): i = d['id']; return self.out({'ok': True, 'user': U[i]} if stamp.get(i) == d['stamp'] else {'ok': False})
        seen.append(d['ip'])
        return self.out({'user': U[3], 'stamp': stamp[3]}) if (d['who'], d['password']) == ('keng', 'รหัสถูก') else self.out({'error': 'ชื่อผู้ใช้ อีเมล หรือรหัสผ่านไม่ถูกต้อง'}, 401)


class C:
    def __init__(s, sid=None): s.ck = {'somelab_sid': sid} if sid else {}

    def __call__(s, m, path, form=None, img=None, origin='http://game', h=None):
        H = {'Host': 'game', 'Cookie': '; '.join(f'{k}={v}' for k, v in s.ck.items()), 'X-Forwarded-For': '10.0.0.7', **(h or {})}; body = None
        if m != 'GET' and origin: H['Origin'] = origin
        if form is not None or img:
            b = uuid.uuid4().hex; body = b''.join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in (form or {}).items())
            for k, v in (img or {}).items(): body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="a.png"\r\n\r\n'.encode() + v + b'\r\n'
            body += f'--{b}--\r\n'.encode(); H['Content-Type'] = 'multipart/form-data; boundary=' + b
        c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=20); c.request(m, path, body, H); r = c.getresponse(); d = r.read(); s.raw = r.msg.get_all('Set-Cookie') or []
        for x in s.raw:
            k, v = x.split(';')[0].split('=', 1); v = v.strip('"')
            if v: s.ck[k] = v
            else: s.ck.pop(k, None)
        s.head = r.headers; s.code, s.text = r.status, d.decode('utf-8', 'replace')
        try: s.json = json.loads(d)
        except ValueError: s.json = None
        return s


n = 0
def ok(what, cond):
    global n; n += 1; print(('ผ่าน ' if cond else 'พลาด ') + what)
    if not cond: srv.kill(); sys.exit(1)


threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1', HUBP), Hub).serve_forever, daemon=True).start()
buf = io.BytesIO(); Image.new('RGB', (80, 80), (200, 60, 30)).save(buf, 'PNG'); PNG = {'image': buf.getvalue()}
with tempfile.TemporaryDirectory() as D:
    open(D + '/key', 'w').write('k' * 64); os.makedirs(D + '/jobs/oldjob'); json.dump({'id': 'oldjob', 'name': 'เก่า', 'status': 'done', 'stage': 'done', 'created': 1}, open(D + '/jobs/oldjob/meta.json', 'w'))
    srv = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'server:app', '--port', str(PORT), '--no-proxy-headers', '--log-level', 'error'], cwd=ROOT + '/app',
                           env={**os.environ, 'ENGINE': 'mock', 'DATA_DIR': D + '/jobs', 'SOMELAB_API': f'http://127.0.0.1:{HUBP}/api.php', 'SOMELAB_KEY': D + '/key', 'RECHECK': '1.5', 'HUB_CACHE': '0.5', 'PYTHONDONTWRITEBYTECODE': '1'}, stdout=subprocess.DEVNULL)
    for _ in range(60):
        try: C()('GET', '/api/health'); break
        except OSError: time.sleep(.3)
    x = C(); ok('ไม่ล็อกอิน เห็นหน้าล็อกอิน', 'เข้าสู่ระบบ img23d' in x('GET', '/').text and x.head['Cache-Control'] == 'no-store')
    for m, p in (('GET', '/api/jobs'), ('GET', '/api/jobs/oldjob'), ('GET', '/api/jobs/oldjob/model.glb'), ('DELETE', '/api/jobs/oldjob'), ('POST', '/api/prepare'), ('POST', '/api/jobs'), ('GET', '/models/hy3d/manifest.json'), ('GET', '/api/status'), ('GET', '//api/jobs'), ('GET', '/api/../api/jobs')): ok(f'ไม่ล็อกอิน {m} {p} ไม่ได้', x(m, p).code in (401, 404) and 'oldjob' not in x.text)
    ok('ไม่มีหน้าเอกสาร API', x('GET', '/docs').code == 404 and x('GET', '/openapi.json').code == 404)
    b = C('b' * 43); ok('เข้าจาก somelab ได้ทันที', 'loadHistory' in b('GET', '/').text and b('GET', '/api/session').json['user']['name'] == 'น้อย'); ok('ไม่มีสิทธิ์ เข้าไม่ได้', C('z' * 43)('GET', '/api/jobs').code == 401)
    k = C(); ok('รหัสผิด', k('POST', '/api/login', {'who': 'keng', 'password': 'ผิด'}).code == 401 and 'ไม่ถูกต้อง' in k.json['detail'] and not k.ck)
    ok('ล็อกอินที่หน้านี้ได้', k('POST', '/api/login', {'who': 'keng', 'password': 'รหัสถูก'}).code == 200 and 'loadHistory' in k('GET', '/').text); ok('ส่ง IP จริงไปให้ somelab', seen[-1] == '10.0.0.7')
    k2 = C(); k2('POST', '/api/login', {'who': 'keng', 'password': 'รหัสถูก'}, h={'X-Forwarded-For': '127.0.0.1', 'CF-Connecting-IP': '203.0.113.4', 'X-Forwarded-Proto': 'https'}); ck = next(c for c in k2.raw if c.startswith('img23d_sid')); ok('cookie ปลอดภัยและ IP จาก Cloudflare', seen[-1] == '203.0.113.4' and all(w in ck for w in ('HttpOnly', 'Secure', 'Path=/img23d/', 'SameSite=lax')))
    ok('เว็บอื่นสั่งงานแทนไม่ได้', k('POST', '/api/jobs', {}, PNG, origin='http://evil').code == 403 and k('POST', '/api/logout', origin=None).code == 403)
    j = b('POST', '/api/jobs', {'remove_bg': 'false'}, PNG).json; ok('สร้างงานได้ และไม่เผยเลขเจ้าของ', b.code == 200 and 'owner' not in j); jid = j['id']
    for _ in range(60):
        if b('GET', f'/api/jobs/{jid}').json['status'] in ('done', 'error'): break
        time.sleep(.3)
    ok('งานเสร็จและดาวน์โหลดได้', b.json['status'] == 'done' and b('GET', f'/api/jobs/{jid}/model.glb').code == 200 and 'private' in b.head['Cache-Control'])
    ok('คนอื่นไม่เห็นงานนี้', k('GET', '/api/jobs').json == [] and all(k(m, f'/api/jobs/{jid}{p}').code == 404 for m, p in (('GET', ''), ('GET', '/model.glb'), ('GET', '/processed.png'), ('DELETE', ''))))
    p = k('POST', '/api/prepare', {'remove_bg': 'false'}, PNG).json['id']; ok('คนอื่นส่งผลหรือยกเลิกงานแทนไม่ได้', b('POST', f'/api/jobs/{p}/fail', {'error': 'x'}).code == 404 and b('POST', f'/api/jobs/{p}/result', {}, {'model': b'x'}).code == 404 and k('GET', f'/api/jobs/{p}').json['status'] == 'client')
    ok('งานเก่าเห็นเฉพาะผู้ดูแล', [q['id'] for q in C('a' * 43)('GET', '/api/jobs').json] == ['oldjob'] and b('GET', '/api/jobs/oldjob').code == 404)
    b('POST', '/api/logout'); ok('ออกแล้วไม่เข้าเองซ้ำ แต่กดเข้าต่อได้', b('GET', '/api/jobs').code == 401 and b('GET', '/api/session').json == {'user': None, 'hub': {'name': 'น้อย'}}); b('POST', '/api/login', {'hub': 'true'}); ok('กดเข้าต่อในชื่อเดิม', b('GET', '/api/jobs').code == 200)
    ok('เข้าต่อโดยไม่มี somelab ไม่ได้', C()('POST', '/api/login', {'hub': 'true'}).code == 401)
    del SID['b' * 43]; time.sleep(.7); ok('ออกจาก somelab แล้วหลุดที่นี่ด้วย แต่คนที่ล็อกอินเองไม่หลุด', b('GET', '/api/jobs').code == 401 and k('GET', '/api/jobs').code == 200)
    up[0] = False; time.sleep(1.7); ok('somelab ล่มชั่วคราว คนที่ล็อกอินไว้ใช้ต่อได้', k('GET', '/api/jobs').code == 200 and C('a' * 42 + 'q')('GET', '/api/jobs').code == 503); up[0] = True
    stamp[3] = 'ใหม่'; time.sleep(1.7); ok('เปลี่ยนรหัสหรือถอนสิทธิ์แล้วหลุด', k('GET', '/api/jobs').code == 401 and k('GET', '/api/jobs').code == 401)
    k2('POST', '/api/logout'); ok('ไฟล์ล็อกอินไม่เปิดให้คนอื่นอ่าน', oct(os.stat(D + '/auth.sqlite3').st_mode)[-3:] == '600')
    srv.kill(); srv.wait()
print(f'ผ่านทั้งหมด {n} ข้อ')
