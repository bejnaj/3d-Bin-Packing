"""Techo aproximado del reacomodo dentro de la caja, SIN física, sobre los cierres de IR-BPP.

Entrada: resultados/<corrida>/t*/cierre_XXXX.pkl (evaluate_a5.py --log-cierre --rescue 32).
En el cierre llega B y no cabe (ni con el rescate). Para cada objeto A sin nada encima:
  orden 1 (temporal): sacar A, poner B, volver a poner A en cualquier lugar bajo los 30 cm;
  orden 2 (mudanza):  sacar A, ponerlo en otro lugar, poner B. No necesita lugar temporal.
A conserva su pose y solo gira en el eje vertical. Luego sigue con los objetos que vienen: directo si cabe, si no
con otro reacomodo, hasta que nada sirva. No comprueba estabilidad ni si A se sostiene en el lugar temporal.
También: último paso en que B todavía cabía (rejilla de 1 cm, 32 giros).

  PROF=2 permite mover dos objetos cuando con uno no alcanza (salida ..._2obj.json).
  python experimentos/reacomodo/techo.py CORRIDA [PROCESOS]   -> resultados/reacomodo/techo_CORRIDA.json (retoma)
"""
import ctypes as C
import glob
import itertools
import json
import multiprocessing as mp
import os
import pickle
import sys

import numpy as np
import torch
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K = os.path.join(ROOT, "IR-BPP/dataset/kitchen")
N, H, S, TECHO, VOL = 32, 0.01, 0.001, 0.30, 0.32 * 0.32 * 0.30
GIROS_B, GIROS_A, MUESTRA = 32, 16, 300
PROF = int(os.environ.get('PROF', 1))  # cuántos objetos se pueden mover por cada objeto que no cabe
L = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "encaje.so"))
D = C.POINTER(C.c_double)


class Forma(C.Structure):
    _fields_ = [("nx", C.c_int), ("ny", C.c_int), ("alto", C.c_double), ("bot", C.c_double * (N * N)),
                ("top", C.c_double * (N * N)), ("m", C.c_ubyte * (N * N))]


assert L.tam() == C.sizeof(Forma)
for fn in ("lugares", "mejor", "parejas"):
    getattr(L, fn).restype = C.c_int
L.lugares.argtypes = [D, C.POINTER(Forma), C.c_int, C.c_double, D, C.c_int]
L.mejor.argtypes = [D, C.POINTER(Forma), C.c_int, C.c_double, D]
L.parejas.argtypes = [D, C.POINTER(Forma), D, C.c_int, C.POINTER(Forma), C.c_int, C.c_double, D]
L.poner.argtypes = [D, C.POINTER(Forma), C.c_int, C.c_int, C.c_double]
L.raster.argtypes = [D, C.POINTER(C.c_int), C.c_int, C.c_int, C.c_int, C.c_double, C.c_double, D, D]
dp = lambda a: a.ctypes.data_as(D)
IDS, MALLAS = torch.load(os.path.join(K, "id2shape.pt")), {}


def malla(i):
    if i not in MALLAS:
        m = trimesh.load(os.path.join(K, "shape_vhacd", IDS[i]))
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        MALLAS[i] = (np.array(m.vertices), np.array(m.faces, np.int32), float(m.volume))
    return MALLAS[i]


def raster(V, F, nx, ny):
    V, F = np.ascontiguousarray(V, float), np.ascontiguousarray(F, np.int32)
    b, t = np.empty(nx * ny), np.empty(nx * ny)
    L.raster(dp(V), F.ctypes.data_as(C.POINTER(C.c_int)), len(F), nx, ny, H, S, dp(b), dp(t))
    return b, t


def rotz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def quat(q):
    return trimesh.transformations.quaternion_matrix([q[3], q[0], q[1], q[2]])[:3, :3]


def formas(item, R, giros):
    """Siluetas de la pose R girada en el eje vertical; se omiten los giros que no caben en planta."""
    V, F, _ = malla(item)
    out = []
    for i in range(giros):
        M = rotz(2 * np.pi * i / giros) @ R
        v = V @ M.T
        v = v - v.min(0)
        e = np.round(v.max(0), 6)
        nx, ny = np.ceil(np.round(e[:2] / H, 6)).astype(int)
        if nx > N or ny > N:
            continue
        b, t = raster(v, F, nx, ny)
        m = t > -1e8
        if not m.any():
            b[:], t[:], m[:] = 0, e[2], True
        f = Forma(nx, ny, e[2])
        k = nx * ny
        f.bot[:k], f.top[:k], f.m[:k] = b.tolist(), t.tolist(), m.astype(int).tolist()
        out.append((f, M))
    if not out:
        return None, [], 0
    arr = (Forma * len(out))(*[f for f, _ in out])
    return arr, [M for _, M in out], len(out)


def mapas(item, R, minimo):
    V, F, _ = malla(item)
    v = V @ R.T
    v = v - v.min(0) + minimo
    b, t = raster(v, F, N, N)
    return b, np.maximum(t, 0)


class Objeto:
    def __init__(self, item, R, minimo):
        self.item, self.R = item, R
        self.bot, self.top = mapas(item, R, minimo)


def alturas(objs):
    return np.max([o.top for o in objs], 0) if objs else np.zeros(N * N)


def nuevo(item, Ms, p):
    return Objeto(item, Ms[int(p[1])], np.array([p[2] * H, p[3] * H, p[0]]))


def muestra(P):
    P = P[np.argsort(P[:, 0], kind="stable")]
    return P if len(P) <= MUESTRA else P[np.unique(np.linspace(0, len(P) - 1, MUESTRA).astype(int))]


def lugares(Hm, fs, n):
    out = np.empty((n * N * N, 4))
    return out[:L.lugares(dp(Hm), fs, n, TECHO, dp(out), len(out))].copy()


def reacomodar(objs, item):
    """Todas las formas de meter `item` moviendo un objeto. Devuelve (resumen por A, mejor escena o None)."""
    fB, MB, nB = formas(item, np.eye(3), GIROS_B)
    res, mejor, sb = [], None, 1e18
    for i, A in enumerate(objs):
        otros = objs[:i] + objs[i + 1:]
        Hm = alturas(otros)
        m = A.bot < 1e8
        if not m.any() or (Hm[m] > A.bot[m] + 0.003).any():
            continue  # tiene algo encima
        r = {"A": A.item, "vol": malla(A.item)[2] / VOL, "orden1": 0, "orden2": 0}
        res.append(r)
        PB = lugares(Hm, fB, nB)
        r["cabe_B_sin_A"] = len(PB)
        if not len(PB):
            continue
        fA, MA, nA = formas(A.item, A.R, GIROS_A)
        if not nA:
            continue
        PA, out = lugares(Hm, fA, nA), np.empty(8)
        for orden, P, f1, f2, n2 in ((1, PB, fB, fA, nA), (2, PA, fA, fB, nB)):
            P = np.ascontiguousarray(muestra(P)) if len(P) else P
            if not len(P):
                continue
            k = L.parejas(dp(Hm), f1, dp(P), len(P), f2, n2, TECHO, dp(out))
            r["orden%d" % orden] = k
            if k:
                b, a = (out[:4], out[4:]) if orden == 1 else (out[4:], out[:4])
                esc = otros + [nuevo(A.item, MA, a), nuevo(item, MB, b)]
                s = alturas(esc).sum()
                if s < sb:
                    sb, mejor = s, esc
    return res, mejor


def libres(objs):
    """Índices de los objetos sin nada encima."""
    out = []
    for i, A in enumerate(objs):
        m, Hm = A.bot < 1e8, alturas(objs[:i] + objs[i + 1:])
        if m.any() and not (Hm[m] > A.bot[m] + 0.003).any():
            out.append(i)
    return out


def reacomodar2(objs, item):
    """Como reacomodar(), pero sacando dos objetos (el segundo puede quedar libre recién al sacar el primero)."""
    fB = formas(item, np.eye(3), GIROS_B)
    mejor, sb, vistos, out = None, 1e18, set(), np.empty(8)
    for i in libres(objs):
        sin_i = objs[:i] + objs[i + 1:]
        for j in libres(sin_i):
            A1, A2 = objs[i], sin_i[j]
            par = frozenset((id(A1), id(A2)))
            if par in vistos:
                continue
            vistos.add(par)
            otros = sin_i[:j] + sin_i[j + 1:]
            Hm = alturas(otros)
            if not len(lugares(Hm, fB[0], fB[2])):
                continue
            tres = [(item, fB), (A1.item, formas(A1.item, A1.R, GIROS_A)), (A2.item, formas(A2.item, A2.R, GIROS_A))]
            if not all(t[1][2] for t in tres):
                continue
            for a, b, c in itertools.permutations(tres):
                P = lugares(Hm, a[1][0], a[1][2])
                if not len(P):
                    continue
                P = P[np.argsort(P[:, 0], kind="stable")]
                for p in P[np.unique(np.linspace(0, len(P) - 1, 24).astype(int))]:
                    G = Hm.copy()
                    L.poner(dp(G), C.byref(a[1][0][int(p[1])]), int(p[2]), int(p[3]), p[0])
                    Q = lugares(G, b[1][0], b[1][2])
                    if not len(Q):
                        continue
                    Q = Q[np.argsort(Q[:, 0], kind="stable")]
                    Q = np.ascontiguousarray(Q[np.unique(np.linspace(0, len(Q) - 1, 24).astype(int))])
                    if L.parejas(dp(G), b[1][0], dp(Q), len(Q), c[1][0], c[1][2], TECHO, dp(out)):
                        esc = otros + [nuevo(a[0], a[1][1], p), nuevo(b[0], b[1][1], out[:4]), nuevo(c[0], c[1][1], out[4:])]
                        v = alturas(esc).sum()
                        if v < sb:
                            mejor, sb = esc, v
    return mejor


def intentar(objs, item):
    """(resumen, escena, objetos movidos)"""
    res, esc = reacomodar(objs, item)
    if esc is not None or PROF < 2:
        return res, esc, 1
    return res, reacomodar2(objs, item), 2


def caja(ruta):
    d = pickle.load(open(ruta, "rb"))
    s = d["secuencia"]
    if "poses" not in d:
        return s, {"sin_cierre": True}
    objs = [Objeto(i, quat(q), p) for i, q, p in zip(d["objetos"], d["quats"], d["poses"])]
    dif = np.abs(alturas(objs) - np.array(d["mapas"][-1]).ravel())
    t, B = len(d["ids"]) - 1, d["ids"][-1]
    assert d["trayectoria"][t] == B
    r = {"util": 100 * d["util"], "vol_B": 100 * malla(B)[2] / VOL, "n": len(objs), "error_mapa": [float(np.median(dif)), float((dif > 0.005).mean())]}
    fB, _, nB = formas(B, np.eye(3), GIROS_B)
    q = np.empty(4)
    cabe = [bool(L.mejor(dp(np.ascontiguousarray(m, float).ravel().copy()), fB, nB, TECHO, dp(q))) for m in d["mapas"]]
    r["ultimo_paso_cabia"] = max([i for i, c in enumerate(cabe) if c], default=-1)
    r["pasos"], r["cabia_al_cierre"] = t, cabe[-1]
    A, esc, esc_mov = intentar(objs, B)
    r["sirve"] = esc is not None
    r["candidatos_A"] = A
    r["sirve1"], r["sirve2"] = any(a["orden1"] for a in A), any(a["orden2"] for a in A)
    # Seguir llenando: cuánto se ganaría con uno y con todos los reacomodos posibles.
    gan, movs, veces, puestos, r["gana_1"] = 0.0, 0, 0, 0, 0.0
    while esc is not None and t < len(d["trayectoria"]):
        objs = esc
        gan += 100 * malla(d["trayectoria"][t])[2] / VOL
        puestos += 1
        movs, veces = movs + esc_mov, veces + (esc_mov > 0)
        if veces == 1:
            r["gana_1"] = gan
        t += 1
        if t >= len(d["trayectoria"]) or d["trayectoria"][t] is None:
            break
        item = d["trayectoria"][t]
        f, M, n = formas(item, np.eye(3), GIROS_B)
        if n and L.mejor(dp(alturas(objs)), f, n, TECHO, dp(q)):
            esc, esc_mov = objs + [nuevo(item, M, q)], 0
        else:
            _, esc, esc_mov = intentar(objs, item)
    r.update(gana_todos=gan, movimientos=movs, puestos=puestos)
    return s, r


if __name__ == "__main__":
    os.chdir(ROOT)
    os.makedirs("resultados/reacomodo", exist_ok=True)
    sal = "resultados/reacomodo/techo_%s%s.json" % (sys.argv[1], "" if PROF == 1 else "_%dobj" % PROF)
    R = json.load(open(sal)) if os.path.exists(sal) else {}
    fs = [f for f in sorted(glob.glob("resultados/%s/t*/cierre_*.pkl" % sys.argv[1])) if str(int(f[-8:-4])) not in R]
    with mp.Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as pool:
        for s, r in pool.imap_unordered(caja, fs):
            R[str(s)] = r
            json.dump(R, open(sal + ".tmp", "w"))
            os.replace(sal + ".tmp", sal)
            print(s, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "candidatos_A"}, flush=True)
    V = [r for r in R.values() if "util" in r]
    n = len(V)
    ms = lambda k: "%+.2f ± %.2f" % (np.mean([r[k] for r in V]), np.std([r[k] for r in V], ddof=1) / n ** .5) if n > 1 else "-"
    print("\n%d cajas · sirve con lugar temporal: %d · con mudanza: %d · en total: %d" % (
        n, sum(r["sirve1"] for r in V), sum(r["sirve2"] for r in V), sum(r["sirve"] for r in V)))
    print("ganancia con 1 reacomodo:", ms("gana_1"), "· con todos:", ms("gana_todos"), "· movimientos por caja: %.1f" % np.mean([r["movimientos"] for r in V]))
    print("pasos entre el último lugar para B y el cierre: mediana %.0f de %.0f" % (np.median([r["pasos"] - r["ultimo_paso_cabia"] for r in V]), np.median([r["pasos"] for r in V])))
