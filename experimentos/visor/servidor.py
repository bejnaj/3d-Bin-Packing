#!/usr/bin/env python3
"""Servidor de los visores (web y app de escritorio). Solo biblioteca estándar; corre con el python del sistema.

  python3 experimentos/visor/servidor.py [--puerto 8765] [--host 127.0.0.1]

Rutas:
  /                     visor web (experimentos/visor/web/index.html)
  /api/cajas            lista de estados en vivo (resultados/live/*.json), el más reciente primero
  /api/estado?n=NOMBRE  un estado (sin n: el más reciente)
  /api/avance           avance de las tareas de experimentos/visor/tareas.json, comprobando que la unidad esté viva
  /mallas/ARCHIVO.obj   mallas exportadas por --live
"""
import argparse, csv, glob, json, os, re, subprocess, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LIVE = os.path.join(RAIZ, "resultados", "live")
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
_cache = {"t": 0, "avance": None}


def activa(u):
    try:
        return subprocess.run(["systemctl", "--user", "is-active", u], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return "desconocido"


def util(corrida):
    r = {}
    for f in glob.glob(os.path.join(RAIZ, "resultados", corrida, "t*", "episodios.csv")):
        for row in csv.DictReader(open(f)):
            r[int(row["secuencia"])] = 100 * float(row["util_sin_rescate"])
    return r


def avance():
    if time.time() - _cache["t"] < 20 and _cache["avance"] is not None:
        return _cache["avance"]
    tareas = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tareas.json")))
    out = []
    for t in tareas:
        e = {"nombre": t["nombre"], "unidad": t["unidad"], "estado": activa(t["unidad"]), "total": t["total"]}
        if t["tipo"] == "cajas":
            x, b = util(t["dir"]), util(t.get("base", "E0_dev"))
            e["hecho"] = len(x)
            comun = sorted(set(x) & set(b))
            if comun:
                d = [x[i] - b[i] for i in comun]
                m = sum(d) / len(d)
                se = (sum((v - m) ** 2 for v in d) / (len(d) - 1)) ** .5 / len(d) ** .5 if len(d) > 1 else None
                e["resultado"] = {"cajas": len(d), "dif": round(m, 2), "ee": None if se is None else round(se, 2),
                                  "mejor": sum(v > 0.01 for v in d), "peor": sum(v < -0.01 for v in d)}
        elif t["tipo"] == "ajuste":
            ult = None
            try:
                with open(os.path.join(RAIZ, t["log"]), errors="ignore") as f:
                    for line in f:
                        if line.startswith("AVANCE"):
                            ult = line.split()
            except OSError:
                pass
            e["hecho"] = int(ult[3]) if ult else 0
            e["hora"] = " ".join(ult[1:3]) if ult else None
        out.append(e)
    vig = None
    try:
        vig = open(os.path.join(RAIZ, "resultados", "logs", "vigilancia.log")).read().splitlines()[-1]
    except Exception:
        pass
    disp = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                disp = int(line.split()[1]) // 1024
    except Exception:
        pass
    res = {"tareas": out, "vigilancia": vig, "memoria_mb": disp, "carga": os.getloadavg()[0],
           "hora": time.strftime("%Y-%m-%d %H:%M:%S")}
    _cache.update(t=time.time(), avance=res)
    return res


def cajas():
    fs = sorted((f for f in glob.glob(os.path.join(LIVE, "*.json")) if os.path.basename(f) != "claude.json"), key=os.path.getmtime, reverse=True)
    return [{"nombre": os.path.basename(f)[:-5], "modificado": int(os.path.getmtime(f))} for f in fs]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, tipo, cache="no-store"):
        self.send_response(code)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        self._send(200, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(WEB, "index.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/api/cajas":
                return self._json(cajas())
            if u.path == "/api/avance":
                return self._json(avance())
            if u.path == "/api/estado":
                n = parse_qs(u.query).get("n", [None])[0]
                if n is None:
                    c = cajas()
                    if not c:
                        return self._json(None)
                    n = c[0]["nombre"]
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", n):
                    return self._send(400, b"nombre invalido", "text/plain")
                return self._send(200, open(os.path.join(LIVE, n + ".json"), "rb").read(), "application/json")
            m = re.fullmatch(r"/mallas/([A-Za-z0-9_.-]+\.obj)", u.path)
            if m:
                return self._send(200, open(os.path.join(LIVE, "mallas", m.group(1)), "rb").read(), "text/plain",
                                  cache="public, max-age=86400")
            self._send(404, b"no existe", "text/plain")
        except FileNotFoundError:
            self._send(404, b"no existe", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    os.makedirs(os.path.join(LIVE, "mallas"), exist_ok=True)
    print("visor en http://%s:%d" % (a.host, a.puerto), flush=True)
    ThreadingHTTPServer((a.host, a.puerto), H).serve_forever()
