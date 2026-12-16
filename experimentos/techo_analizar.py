"""Cuanto se puede ganar eligiendo entre los K candidatos, segun el piloto del techo.

La ganancia se mide sin hacerse trampa: se elige con una mitad de los futuros y se
mide con la otra mitad (elegir y medir con los mismos la infla).
"""
import glob
import gzip
import pickle
import sys

import numpy as np

carpeta = sys.argv[1] if len(sys.argv) > 1 else "techo_piloto"
D = [(f, d) for f in sorted(glob.glob("resultados/{}/*/pruebas/*.gz".format(carpeta)))
     for d in pickle.load(gzip.open(f))["decisiones"]]
rng = np.random.RandomState(0)
print(len(D), "decisiones de", len({f for f, _ in D}), "cajas")
for K in (2, 3, 5, 8):
    for m in (4, 8):
        g = np.zeros(len(D))
        for n, (_, d) in enumerate(D):
            r = 100 * d["returns"][:K]
            for _ in range(200):
                o = rng.permutation(r.shape[1])
                a, b = r[:, o[:m]], r[:, o[m:]]
                i = int(np.argmax((a - a[0]).mean(1)))
                g[n] += (b[i] - b[0]).mean() / 200
        by = np.array([g[[i for i, (f, _) in enumerate(D) if f == x]].mean() for x in sorted({f for f, _ in D})])
        print("K={} eligiendo con {:2d} futuros: {:+.2f} puntos por decision (+- {:.2f} entre cajas)".format(
            K, m, g.mean(), by.std(ddof=1) / len(by) ** 0.5 if len(by) > 1 else 0))
print("ruido por futuro (desv. de la diferencia con el 1.o): {:.1f} puntos".format(
    np.mean([(100 * (d["returns"][1:] - d["returns"][0])).std(1, ddof=1).mean() for _, d in D if len(d["returns"]) > 1])))
for lo, hi in ((0, 8), (8, 16), (16, 99)):
    s = [100 * (d["returns"].mean(1).max() - d["returns"].mean(1)[0]) for _, d in D if lo <= d["step"] < hi]
    if s:
        print("objetos {}-{}: mejor promedio menos el de la red {:+.1f} (inflado), n={}".format(lo, hi, np.mean(s), len(s)))
