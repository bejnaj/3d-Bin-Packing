"""A1: ¿habia posiciones con menos huecos que la que eligio la red?

    python experimentos/a1_margen_huecos.py resultados/A1_kitchen
Para cada decision calcula, solo con geometria (sin simular), el hueco tapado que
agregaria cada posicion factible, y compara la elegida con las demas.
Es paso a paso: no dice cuanto subiria la utilizacion final.
"""
import glob, gzip, os, pickle, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.abspath(sys.argv[1])
os.chdir(os.path.join(ROOT, "IR-BPP")); sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
from tools import gen_ray_origin_direction, load_mesh_plain, shot_item  # noqa: E402

CELL, VOL = 0.01, 0.32 * 0.32 * 0.30
names = torch.load("dataset/kitchen/id2shape.pt")
RO, RD = gen_ray_origin_direction(32, 32, CELL, False, shift=0.001)
cache = {}


def shapes(k):
    if k not in cache:
        cache[k] = []
        for m in load_mesh_plain("dataset/kitchen/shape_vhacd/" + names[k], 8, "BoundingBox", 1):
            nx, ny = np.ceil(np.round(m.extents[:2], 6) / CELL).astype(int)
            cache[k].append(None if max(nx, ny) > 32 else shot_item(m, RO, RD, nx, ny))
    return cache[k]


rows, boxes = [], 0
for f in sorted(glob.glob(os.path.join(RES, "*/estados/*.gz"))):
    boxes += 1
    for s in pickle.load(gzip.open(f, "rb"))["decisiones"][:-1]:
        hm, sh = s["heightmap"].astype(float), shapes(s["item_id"])
        rot, cx, cy = s["accion"][:3].astype(int)
        added, chosen = [], None
        for r, x, y in np.argwhere(s["factible"]):
            if sh[r] is None:
                continue
            top, _, mt, _ = sh[r]
            h = hm[2 * x:2 * x + top.shape[0], 2 * y:2 * y + top.shape[1]]
            new = np.where(mt > 0, np.maximum(h, s["posZmap"][r, x, y] + top), h)
            v = ((new - h).sum() * CELL ** 2) / VOL - s["item_ratio"]
            added.append(v)
            if (r, x, y) == (rot, cx, cy):
                chosen = v
        if chosen is None:
            print("sin elegida", f, s["n_puestos"]); continue
        a = np.array(added)
        rows.append((s["n_puestos"], chosen, a.min(), np.median(a), (a < chosen - 1e-9).mean(), len(a)))
R = np.array(rows)
print(boxes, "cajas,", len(R), "decisiones,", int(np.median(R[:, 5])), "posiciones factibles (mediana)")
for n, sel in (("todas", R[:, 0] >= 0), ("objetos 1-10", R[:, 0] < 10), ("11-20", (R[:, 0] >= 10) & (R[:, 0] < 20)), ("21+", R[:, 0] >= 20)):
    q = R[sel]
    if len(q):
        print("{:13s} hueco agregado, % de la caja: elegida {:.2f}  minimo {:.2f}  mediana de todas {:.2f} | posiciones mejores que la elegida {:.0f} % (mediana)".format(
            n, *(100 * q[:, i].mean() for i in (1, 2, 3)), 100 * np.median(q[:, 4])))
print("suma por caja: elegida {:.1f}  minimo {:.1f}".format(100 * R[:, 1].sum() / boxes, 100 * R[:, 2].sum() / boxes))
