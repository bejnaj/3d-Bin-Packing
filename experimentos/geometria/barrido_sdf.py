"""TSDF tipo SDF-Pack (a5/sdf.py) frente a IR-BPP, caja por caja.

  python experimentos/geometria/barrido_sdf.py DATOS DESDE HASTA PROCESOS VARIANTE ...
  VARIANTE: sdfpack | hm | refina | q+sdf@L | q+hm@L      (k1 = IR-BPP se corre siempre)
  FISICA=none|fast|full en el entorno (por defecto fast = LCP_SI, a <=0,1 puntos de la completa).
  Guarda caja por caja en resultados/geometria/sdf_<DATOS>_<FISICA>.json: si se corta (o se apaga el PC),
  relanzar lo mismo y retoma; solo se pierden las cajas que estaban a medias. Sin rescate.
"""
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aprender_q as A  # noqa: E402

FISICA = os.environ.get("FISICA", "fast")
assert FISICA in ("none", "fast", "full")


def iniciar(datos):
    A.iniciar(datos, "resultados/geometria/%s.bin" % datos, fisica={"none": False, "fast": "fast", "full": True}[FISICA])


def caja(t):
    from a5 import sdf
    from a5.rescue import rescue_step
    var, seq = t
    env, torch = A.W["env"], A.W["torch"]
    if env.unwrapped.interface is not None:
        env.unwrapped.interface.close()
        env.unwrapped.interface = None
    torch.manual_seed(seq)
    np.random.seed(seq)
    state, done, b, dqn = env.reset(index=seq), False, env.unwrapped, A.W["dqn"]
    while not done:
        if var in ("sdfpack", "hm"):
            pos = sdf.grid_choice(b, var)
            if pos is None:  # no cabe en ningun lado: IR-BPP cierra la caja con cualquier accion
                state, _, done, _ = env.step(0)
            else:
                state, _, done, _ = rescue_step(env, pos, sdf.N_ROT)
            continue
        st = torch.FloatTensor(state).reshape((1, -1)).to(A.W["args"].device)
        mask = A.W["mask"](st, A.W["args"], 1)
        q = A.W["q"](dqn, st, mask).cpu().numpy().astype(np.float64)
        q[mask[0].cpu().numpy() == 0] = -math.inf
        if var == "k1":
            a = int(np.argmax(q))
        elif var == "refina":
            a = int(np.argmax(q))
            pos = sdf.refine_choice(b, a) if np.isfinite(q[a]) else None
            if pos is not None:
                state, _, done, _ = rescue_step(env, pos, sdf.N_ROT)
                continue
        else:
            crit, lam = var[2:].split("@")
            a = sdf.q_choice(b, q, crit, float(lam))
        state, _, done, _ = env.step(a)
    return 100 * b.get_ratio()


def main():
    datos, d, h, pr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    vars_ = ["k1"] + [v for v in sys.argv[5:] if v != "k1"]
    ruta = os.path.join(A.ROOT, "resultados/geometria/sdf_%s_%s.json" % (datos, FISICA))
    R = json.load(open(ruta)) if os.path.exists(ruta) else {}
    pool = mp.get_context("spawn").Pool(pr, iniciar, (datos,))
    tareas = [(v, s) for v in vars_ for s in range(d, h + 1) if str(s) not in R.get(v, {})]
    # Todas las variantes mezcladas: si se corta a la mitad, hay de todo para comparar.
    tareas.sort(key=lambda t: (t[1], vars_.index(t[0])))
    for t, u in zip(tareas, pool.imap(caja, tareas, chunksize=1)):
        R.setdefault(t[0], {})[str(t[1])] = u
        tmp = ruta + ".tmp"
        json.dump(R, open(tmp, "w"))
        os.replace(tmp, ruta)
        print(t[0], t[1], "%.2f" % u, flush=True)
    seqs = [str(s) for s in range(d, h + 1)]
    base = np.array([R["k1"][s] for s in seqs])
    print("%s %d-%d fisica %s  IR-BPP (k1) %.2f" % (datos, d, h, FISICA, base.mean()))
    for v in vars_[1:]:
        dif = np.array([R[v][s] for s in seqs]) - base
        print("%-12s %+5.2f +- %.2f  mejor %2d peor %2d" % (v, dif.mean(), dif.std(ddof=1) / np.sqrt(len(dif)),
              (dif > .01).sum(), (dif < -.01).sum()), flush=True)


if __name__ == "__main__":
    main()
