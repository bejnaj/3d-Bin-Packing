#!/usr/bin/env python3
"""Resumen compacto (unos pocos KB) para la página de claude.ai, que no puede leer este PC.

  python3 experimentos/visor/exportar_claude.py   ->   resultados/live/claude.json

Trae el avance de las tareas (lo mismo que /api/avance del servidor, comprobando que cada unidad esté viva)
y la caja en vivo más reciente con cada objeto reducido a su caja envolvente en el marco del cuerpo
(mín y máx de la malla) más su pose, para dibujarlo sin mandar mallas.
Formato de cada objeto: [x, y, z, qx, qy, qz, qw, mínx, míny, mínz, máxx, máxy, máxz, nuevo(0/1)].
"""
import glob, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import servidor as S  # noqa: E402

_lim = {}


def limites(nombre):
    if nombre not in _lim:
        lo, hi = [1e9] * 3, [-1e9] * 3
        try:
            with open(os.path.join(S.LIVE, "mallas", nombre)) as f:
                for line in f:
                    if line.startswith("v "):
                        v = [float(t) for t in line.split()[1:4]]
                        lo = [min(a, b) for a, b in zip(lo, v)]
                        hi = [max(a, b) for a, b in zip(hi, v)]
        except OSError:
            lo, hi = [-1, -1, -1], [1, 1, 1]
        _lim[nombre] = [round(x, 1) for x in lo + hi]
    return _lim[nombre]


def caja_reciente():
    c = S.cajas()
    if not c:
        return None
    e = json.load(open(os.path.join(S.LIVE, c[0]["nombre"] + ".json")))
    r = lambda v, k=2: round(v, k)
    objs = [[r(o["pos"][0], 1), r(o["pos"][1], 1), r(o["pos"][2], 1)] + [r(q, 3) for q in o["quat"]]
            + limites(o["malla"]) + [1 if o.get("nuevo") else 0] for o in e["objetos"]]
    emp = e.get("empuje")
    empuje = None
    if emp and emp.get("pruebas"):
        v0 = emp.get("v0", emp.get("h0"))
        empuje = {"elegido": emp.get("elegido"), "inicio": emp.get("inicio"),
                  "pruebas": [[None if t[0] is None or v0 is None else round(t[0] - v0, 3), round(t[1], 1),
                               round(t[2], 1) if len(t) > 2 else None, t[3] if len(t) > 3 else None,
                               (emp.get("tries") or [None] * len(emp["pruebas"]))[i]] for i, t in enumerate(emp["pruebas"])]}
    return {"nombre": e["nombre"], "corrida": e.get("corrida"), "caja": e["caja"], "paso": e["paso"],
            "terminado": e.get("terminado", False), "utilizacion": e["utilizacion"], "hora": e["hora"],
            "contenedor": e["contenedor"], "objetos": objs,
            "candidatos": [[c["x"], c["y"], c["z"], c["giro"], c["q"]] for c in e.get("candidatos", [])[:8]],
            "empuje": empuje}


if __name__ == "__main__":
    S._cache["t"] = 0
    out = {"generado": time.strftime("%Y-%m-%d %H:%M:%S"), "avance": S.avance(), "caja": caja_reciente()}
    ruta = os.path.join(S.LIVE, "claude.json")
    with open(ruta + ".tmp", "w") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(ruta + ".tmp", ruta)
    print(ruta, os.path.getsize(ruta), "bytes")
