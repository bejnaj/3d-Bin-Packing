"""Una medida a la vez: nota = Q +- dosis x medida, en las mismas cajas que IR-BPP (pareado).
  python experimentos/geometria/barrido_q.py DATOS SALIDA DESDE HASTA DOSIS [PROCESOS]
DOSIS en unidades de Q: cuanto mueve la nota la medida, comparado con lo que varia Q entre candidatos."""
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aprender_q as A  # noqa: E402

NOM = ["apoyo", "tope", "hueco_tapado", "sube_mapa", "contacto_abajo", "pared", "contacto_lado", "desnivel",
       "desnivel2", "esquina", "hueco_x_llena", "tope_x_llena", "borde_libre"]


def main():
    datos, salida, d, h, dosis = sys.argv[1], os.path.join(A.ROOT, sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    os.makedirs(salida, exist_ok=True)
    seqs = list(range(d, h + 1))
    confs = [("irbpp", [0.0] * 13)]
    for i, n in enumerate(NOM):
        for sg in (1, -1):
            w = [0.0] * 13
            w[i] = sg * dosis * 0.112 / A.ESCALA[i]
            confs.append(("%s%s" % ("+" if sg > 0 else "-", n), w))
    arch = os.path.join(salida, "barrido_%d_%d_%g.csv" % (d, h, dosis))
    hechas = set()
    if os.path.exists(arch):
        hechas = {x.split(",")[0] for x in open(arch).read().split("\n")[1:] if x}
    else:
        open(arch, "w").write("conf," + ",".join(map(str, seqs)) + "\n")
    pool = mp.get_context("spawn").Pool(procs, A.iniciar, (datos, "resultados/geometria/%s.bin" % datos))
    for nombre, w in confs:
        if nombre in hechas:
            continue
        u = [100 * r[0] for r in pool.map(A.caja, [(w, s) for s in seqs], chunksize=1)]
        with open(arch, "a") as f:
            f.write(nombre + "," + ",".join("%.4f" % x for x in u) + "\n")
    rows = [x.split(",") for x in open(arch).read().split("\n")[1:] if x]
    base = np.array(rows[0][1:], float)
    print("%-16s %6.2f" % ("irbpp", base.mean()))
    for r in rows[1:]:
        dif = np.array(r[1:], float) - base
        print("%-16s %+6.2f +- %.2f   mejor %2d peor %2d" % (r[0], dif.mean(), dif.std(ddof=1) / np.sqrt(len(dif)),
                                                         (dif > 0.01).sum(), (dif < -0.01).sum()), flush=True)


if __name__ == "__main__":
    main()
