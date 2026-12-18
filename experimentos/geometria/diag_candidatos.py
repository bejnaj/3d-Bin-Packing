"""Diagnostico: ¿hay lugares mejores fuera de los candidatos de IR-BPP? Sin fisica, decide IR-BPP.

En cada decision mide, en TODA la grilla de acciones (giro x X x Y validos) y en los candidatos de IR-BPP:
  sube = cuanto crece el mapa de alturas (cm3)   ratio = sube / volumen del objeto
  ratio < 1: el objeto se mete en huecos o cavidades; ratio > 1: deja hueco tapado bajo el.
  python experimentos/geometria/diag_candidatos.py DATOS DESDE HASTA [PROCESOS]
"""
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aprender_q as A  # noqa: E402
import ctypes
A.np, A.ctypes = np, ctypes


def hundido(b, rxy):
    geo = A.W["geo"]
    if not hasattr(geo, "_hl"):
        geo.lib.hundido_lote.argtypes = [A.np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"), A.ctypes.c_int, A.ctypes.c_int,
                                         A.np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
                                         A.np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
        geo._hl = True
    r = np.ascontiguousarray(np.stack([rxy[:, 0], 2 * rxy[:, 1], 2 * rxy[:, 2]], 1).astype(np.int32))
    out = np.zeros(len(r), np.float32)
    geo.lib.hundido_lote(np.ascontiguousarray(100 * b.space.heightmapC, np.float32), int(b.next_item_ID), len(r), r, out)
    return out


def caja(seq):
    W, env, torch = A.W, A.W["env"], A.W["torch"]
    if env.unwrapped.interface is not None:
        env.unwrapped.interface.close()
        env.unwrapped.interface = None
    torch.manual_seed(seq)
    np.random.seed(seq)
    state, done, b, filas = env.reset(index=seq), False, env.unwrapped, []
    while not done:
        st = torch.FloatTensor(state).reshape((1, -1)).to(W["args"].device)
        q = W["q"](W["dqn"], st, W["mask"](st, W["args"], 1)).cpu().numpy().astype(np.float64)
        a = int(np.argmax(q))
        ok_c = np.flatnonzero(np.isfinite(q))
        if len(ok_c):
            todos = np.argwhere(b.space.naiveMask > 0)  # (giro, x, y) de toda la grilla
            h_all = hundido(b, todos)
            h_c = hundido(b, b.candidates[ok_c, :3].astype(int))
            h_a = h_c[list(ok_c).index(a)]
            filas.append((seq, len(todos), len(ok_c), h_all.max(), h_c.max(), h_a,
                          (h_all >= 2).sum(), (h_c >= 2).sum(), b.space.heightmapC.max() * 100))
        state, _, done, _ = env.step(a)
    return filas


def main():
    datos, d, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    pool = mp.get_context("spawn").Pool(procs, A.iniciar, (datos, "resultados/geometria/%s.bin" % datos))
    F = np.array([r for x in pool.map(caja, range(d, h + 1), chunksize=1) for r in x], float)
    out = os.path.join(A.ROOT, "resultados", "diag_candidatos_%s_%d_%d.csv" % (datos, d, h))
    np.savetxt(out, F, delimiter=",", fmt="%.4f",
               header="seq,n_grilla,n_cand,hund_max_grilla,hund_max_cand,hund_elegido,n_hund_grilla,n_hund_cand,altura_max_cm")
    _, ng, nc, mg, mc, ma, cg, cc, hmax = F.T
    print("decisiones %d  lugares validos en la grilla %.0f  candidatos IR-BPP %.0f (medianas)" % (len(F), np.median(ng), np.median(nc)))
    print("hundimiento maximo (cm): grilla %.1f  candidatos %.1f  elegido %.1f (medianas)" % (np.median(mg), np.median(mc), np.median(ma)))
    hay = cg > 0
    print("decisiones con algun lugar hundido >= 2 cm en la grilla: %d (%.0f %%)" % (hay.sum(), 100 * hay.mean()))
    print("  de esas, con alguno entre los candidatos: %d   sin ninguno: %d" % ((hay & (cc > 0)).sum(), (hay & (cc == 0)).sum()))
    print("  IR-BPP eligio uno hundido >= 2 cm: %d" % (ma >= 2).sum())
    print("  lugares hundidos: grilla %.0f, candidatos %.0f (promedio por decision con alguno)" % (cg[hay].mean() if hay.any() else 0, cc[hay].mean() if hay.any() else 0))
    print("archivo:", out)


if __name__ == "__main__":
    main()
