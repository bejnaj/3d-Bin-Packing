"""A1: donde queda el espacio vacio y por que termina cada secuencia.

    python experimentos/a1_analizar.py resultados/A1_kitchen
Lee los estados de a1_registrar.py. No simula: que un objeto «quepa» aqui es solo
geometrico (el mismo criterio del mapa de alturas que usa IR-BPP).
"""

import csv
import glob
import gzip
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.abspath(sys.argv[1])
os.chdir(os.path.join(ROOT, "IR-BPP"))
sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
from tools import gen_ray_origin_direction, getRotationMatrix, load_mesh_plain, shot_item  # noqa: E402

BIN = np.array([0.32, 0.32, 0.30])
CELL = 0.01
VOL = BIN.prod()
names = torch.load("dataset/kitchen/id2shape.pt")
RO, RD = gen_ray_origin_direction(32, 32, CELL, False, shift=0.001)
_cache = {}


def shapes(k):
    """16 giros (los 8 primeros son los de IR-BPP): (alto, mapa inferior, mascara)."""
    if k not in _cache:
        out = []
        for m in load_mesh_plain(os.path.join("dataset/kitchen/shape_vhacd", names[k]), 16, "BoundingBox", 1):
            e = np.round(m.extents, 6)
            nx, ny = np.ceil(e[:2] / CELL).astype(int)
            if nx > 32 or ny > 32:
                continue
            _, low, _, mask = shot_item(m, RO, RD, nx, ny)
            out.append((len(out), e, np.asarray(low), np.asarray(mask)))
        _cache[k] = out
    return _cache[k]


def overflow(hm, k, step, rots):
    """Cuanto sobresale (m) el objeto en la mejor posicion; <= 0 significa que cabe."""
    best = np.inf
    for i, e, low, mask in shapes(k)[:rots]:
        nx, ny = low.shape
        for x in range(0, 32 - nx + 1, step):
            for y in range(0, 32 - ny + 1, step):
                z = ((hm[x:x + nx, y:y + ny] - low) * mask).max()
                best = min(best, z + e[2] - BIN[2])
    return round(float(best), 6)


rows = []
for f in sorted(glob.glob(os.path.join(RES, "*/estados/*.pkl.gz"))):
    d = pickle.load(gzip.open(f, "rb"))
    last = d["decisiones"][-1]
    hm = last["heightmap"].astype(float)
    under = hm.sum() * CELL ** 2 / VOL
    top = hm.max()
    k = last["item_id"]
    rows.append({
        "secuencia": d["secuencia"], "objetos": last["n_puestos"], "utilizacion": last["ratio"],
        "hueco_tapado": under - last["ratio"],
        "valles": top / BIN[2] - under,
        "sobre_el_mas_alto": 1 - top / BIN[2],
        "altura_media_cm": 100 * hm.mean(), "altura_max_cm": 100 * top,
        "ultimo": names[k], "ultimo_vol": last["item_ratio"],
        "ultimo_alto_cm": 100 * last["extents"][0][2],
        "factible_irbpp": int(last["factible"].any()),
        "falta_cm": 100 * overflow(hm, k, 2, 8),
        "falta_1cm": 100 * overflow(hm, k, 1, 8),
        "falta_1cm_16giros": 100 * overflow(hm, k, 1, 16),
        "vol_medio_puestos": last["ratio"] / max(1, last["n_puestos"]),
        "perdidos": len(d["decisiones"]) - 1 - last["n_puestos"],
        "ult_id": k, "puestos": last["puestos"],
        "hm": hm,
    })

out = os.path.join(RES, "a1.csv")
with open(out, "w", newline="") as f:
    keys = [c for c in rows[0] if c not in ("hm", "puestos")]
    w = csv.DictWriter(f, keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

col = lambda c: np.array([r[c] for r in rows], float)  # noqa: E731
print(len(rows), "cajas")
for c in ("utilizacion", "hueco_tapado", "valles", "sobre_el_mas_alto"):
    print("{:20s} {:5.1f} %  (sd {:.1f})".format(c, 100 * col(c).mean(), 100 * col(c).std(ddof=1)))
for c in ("altura_media_cm", "altura_max_cm", "ultimo_alto_cm", "falta_cm", "perdidos"):
    print("{:20s} media {:.1f}  mediana {:.1f}  min {:.1f}  max {:.1f}".format(
        c, col(c).mean(), np.median(col(c)), col(c).min(), col(c).max()))
print("volumen del ultimo / medio de los puestos: mediana {:.1f}".format(
    np.median(col("ultimo_vol") / col("vol_medio_puestos"))))
print("control, cabia segun IR-BPP:", int(col("factible_irbpp").sum()), " segun este script:", int((col("falta_cm") <= 0).sum()))
for c in ("falta_1cm", "falta_1cm_16giros"):
    print("cabria con", c, int((col(c) <= 0).sum()), "de", len(rows))
for t in (1, 2, 3, 5):
    print("le faltaban <= {} cm: {}".format(t, int((col("falta_cm") <= t).sum())))
pre = {}
for r in rows:
    pre[r["ultimo"].split("/")[0]] = pre.get(r["ultimo"].split("/")[0], 0) + 1
print("tipo del ultimo:", pre)
allp = [names[i].split("/")[0] for r in rows for i in r["puestos"]]
print("tipo de los puestos:", {t: allp.count(t) for t in set(allp)})
