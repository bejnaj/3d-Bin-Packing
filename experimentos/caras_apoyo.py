"""¿Sirve poder elegir la cara de apoyo? Prueba geometrica, sin simular.

    python experimentos/caras_apoyo.py resultados/A1_kitchen
1) En cada caja cerrada: ¿el objeto que no cupo cabe apoyado en otra cara? (misma grilla de IR-BPP: 2 cm, 8 giros)
2) En cada decision: hasta que altura llega el objeto (apoyo + alto) en el lugar mas bajo, con su pose y con otras.
Poses: "dada" (la que trae la secuencia), "guardadas" (las del mismo objeto en id2shape.pt) y "estables p%"
(dada + las que trimesh da como estables con probabilidad >= p).
Que quepa es solo geometrico: no asegura que se quede quieto ni cuanto sube la utilizacion final.
"""
import csv, glob, gzip, os, pickle, sys
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.abspath(sys.argv[1])
os.chdir(os.path.join(ROOT, "IR-BPP")); sys.path.insert(0, os.getcwd())
import torch, trimesh  # noqa: E401,E402
from tools import gen_ray_origin_direction, shot_item  # noqa: E402

CELL, H, VOL = 0.01, 0.30, 0.32 * 0.32 * 0.30
names = torch.load("dataset/kitchen/id2shape.pt")
RO, RD = gen_ray_origin_direction(32, 32, CELL, False, shift=0.001)
_mesh, _shots, _poses = {}, {}, {}


def mesh(k):
    if k not in _mesh:
        _mesh[k] = trimesh.load("dataset/kitchen/shape_vhacd/" + names[k])
    return _mesh[k]


def poses(k):
    """[(grupo, malla)]: grupo 0 dada, 1 guardada, 2 estable >= 5 %, 3 estable >= 1 %."""
    if k not in _poses:
        out = [(0, mesh(k))]
        # Solo los "smoothed_N" traen varias poses; board_4 y board_8 son tablas distintas.
        if "smoothed_" in names[k]:
            same = [j for j in names if j != k and names[j][:-6] == names[k][:-6]]
            for j in same:
                assert abs(mesh(j).volume / mesh(k).volume - 1) < 0.10, (names[j], names[k])
            out += [(1, mesh(j)) for j in same]
        T, pr = trimesh.poses.compute_stable_poses(mesh(k).convex_hull, center_mass=mesh(k).center_mass, threshold=0.01)
        for t, q in zip(T, pr):
            if t[2, 2] > 0.999:  # misma cara que la dada
                continue
            m = mesh(k).copy(); m.apply_transform(t)
            out.append((2 if q >= 0.05 else 3, m))
        _poses[k] = out
    return _poses[k]


def shots(k):
    if k not in _shots:
        out = []
        for g, m0 in poses(k):
            for r in range(8):
                m = m0.copy()
                m.apply_transform(trimesh.transformations.rotation_matrix(r * np.pi / 4, [0, 0, 1]))
                e = np.round(m.extents, 6)
                nx, ny = np.ceil(np.round(e[:2] / CELL, 6)).astype(int)
                if max(nx, ny) > 32 or e[2] > H:
                    continue
                _, low, _, mask = shot_item(m, RO, RD, nx, ny)
                out.append((g, e[2], low, mask))
        _shots[k] = out
    return _shots[k]


def tops(hm, k):
    """Altura minima a la que llega el objeto, por grupo acumulado: dada, +guardadas, +5 %, +1 % (todas)."""
    best = [np.inf] * 4
    for g, alto, low, mask in shots(k):
        nx, ny = low.shape
        for x in range(0, 33 - nx, 2):
            for y in range(0, 33 - ny, 2):
                best[g] = min(best[g], ((hm[x:x + nx, y:y + ny] - low) * mask).max() + alto)
    a, b, c, d = best
    return [a, min(a, b), min(a, c), min(a, b, c, d)]


def box(f):
    d = pickle.load(gzip.open(f, "rb")); s = d["decisiones"]
    t = [tops(x["heightmap"].astype(float), x["item_id"]) for x in s]
    return d["secuencia"], s[-1]["ratio"], s[-1]["item_ratio"], names[s[-1]["item_id"]], t


if __name__ == "__main__":
    with Pool(4) as pool:
        R = sorted(pool.map(box, glob.glob(os.path.join(RES, "*/estados/*.pkl.gz")), chunksize=1))
    G = ["dada", "+guardadas", "+estables 5%", "todas (1%)"]
    n = len(R)
    n_p = [[sum(g in s for g, _ in poses(k)) for k in names] for s in ((0,), (0, 1), (0, 2), (0, 1, 2, 3))]
    print(n, "cajas; poses por objeto (media):", {a: round(float(np.mean(b)), 1) for a, b in zip(G, n_p)})
    last = np.array([r[4][-1] for r in R]); vol = np.array([r[2] for r in R])
    for i, g in enumerate(G):
        ok = np.round(last[:, i] - H, 6) <= 0
        print("%-13s ultimo objeto cabe en %2d/%d; si se quedara ahi, +%.2f puntos por caja" % (g, ok.sum(), n, 100 * (vol * ok).sum() / n))
    T = np.array([x for r in R for x in r[4][:-1]]); m = np.isfinite(T).all(1)
    for i, g in enumerate(G):
        print("%-13s altura del tope del objeto en su mejor lugar: %.2f cm (%d decisiones)" % (g, 100 * T[m, i].mean(), m.sum()))
    with open(os.path.join(RES, "caras.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["caja", "util", "vol_ultimo", "objeto"] + ["exceso_cm " + g for g in G])
        for r, l in zip(R, last):
            w.writerow([r[0], r[1], r[2], r[3]] + [round(100 * (v - H), 2) for v in l])
