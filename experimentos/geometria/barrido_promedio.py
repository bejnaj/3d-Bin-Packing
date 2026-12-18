"""Sin fisica: (1) promediar Q sobre K tomas distintas de 1024 puntos de la nube del objeto
(la red sortea los puntos en cada pasada); (2) juntar con otra red preentrenada (nota estandarizada).

  python experimentos/geometria/barrido_promedio.py DATOS DESDE HASTA PROCESOS VARIANTE ...
  VARIANTE: k<K>  (p. ej. k8)   |   k<K>+<red>[@peso]  (p. ej. k1+general, k1+general@0.3+abc@0.5)
  Guarda caja por caja en resultados/geometria/promedio_<DATOS>.json: si se corta, relanzar y retoma.
  FISICA=1 en el entorno: fisica original de IR-BPP (guarda en promedio_<DATOS>_fisica.json).
"""
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aprender_q as A  # noqa: E402

OTRAS = {}
FISICA = os.environ.get("FISICA") == "1"


def iniciar(datos, redes):
    A.iniciar(datos, "resultados/geometria/%s.bin" % datos, fisica=FISICA)
    import gc
    from agent import Agent
    a, base = A.W["args"], A.W["dqn"].online_net
    a.shapeArray = a.shapeArray[:, :1].copy()  # la red principal ya tiene su copia; soltar la de 100 000 puntos
    old = a.model
    for r in redes:  # las otras redes nacen con nube minima y usan la de la red principal (General/ABC no caben x3)
        a.model = os.path.join(A.IRBPP, "models", r + "_online.pt")
        OTRAS[r] = Agent(a)
        OTRAS[r].target_net = None
        net = OTRAS[r].online_net
        net.eval()
        net.shapeArray = net.orginArray = base.shapeArray
    a.model = old
    gc.collect()


def q_media(dqn, st, K):
    torch = A.W["torch"]
    with torch.no_grad():
        q = sum((dqn.online_net(st) * dqn.support).sum(2)[0] for _ in range(K)) / K  # la red sortea puntos 1 vez por pasada
        return q.cpu().numpy().astype(np.float64)


def estd(q, ok):
    v = q[ok]
    return (q - v.mean()) / (v.std() + 1e-9)


def caja(t):
    var, seq = t
    env, torch = A.W["env"], A.W["torch"]
    if env.unwrapped.interface is not None:
        env.unwrapped.interface.close()
        env.unwrapped.interface = None
    torch.manual_seed(seq)
    np.random.seed(seq)
    K = int(var.split("+")[0][1:])
    otras = [(x.split("@")[0], float(x.split("@")[1]) if "@" in x else 1.0) for x in var.split("+")[1:]]
    state, done, b, dqn = env.reset(index=seq), False, env.unwrapped, A.W["dqn"]
    cambios = n = 0
    while not done:
        st = torch.FloatTensor(state).reshape((1, -1)).to(A.W["args"].device)
        ok = A.W["mask"](st, A.W["args"], 1)[0].cpu().numpy() != 0
        q = q_media(dqn, st, K)
        if otras and ok.any():
            q = estd(q, ok) + sum(w * estd(q_media(OTRAS[r], st, K), ok) for r, w in otras)
        q[~ok] = -math.inf
        state, _, done, _ = env.step(int(np.argmax(q)))
    return 100 * b.get_ratio()


def main():
    datos, d, h, pr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    vars_ = ["k1"] + sys.argv[5:]
    redes = sorted({x.split("@")[0] for v in vars_ for x in v.split("+")[1:]})
    ruta = os.path.join(A.ROOT, "resultados/geometria/promedio_%s%s.json" % (datos, "_fisica" if FISICA else ""))
    R = json.load(open(ruta)) if os.path.exists(ruta) else {}
    pool = mp.get_context("spawn").Pool(pr, iniciar, (datos, redes))
    for v in vars_:
        R.setdefault(v, {})
        falta = [s for s in range(d, h + 1) if str(s) not in R[v]]
        for s, u in zip(falta, pool.imap(caja, [(v, s) for s in falta], chunksize=1)):
            R[v][str(s)] = u
            tmp = ruta + ".tmp"
            json.dump(R, open(tmp, "w"))
            os.replace(tmp, ruta)
        print(v, "listo", flush=True)
    seqs = [str(s) for s in range(d, h + 1)]
    base = np.array([R["k1"][s] for s in seqs])
    print("%s %d-%d  IR-BPP (k1) %.2f" % (datos, d, h, base.mean()))
    for v in vars_[1:]:
        dif = np.array([R[v][s] for s in seqs]) - base
        print("%-12s %+5.2f +- %.2f  mejor %2d peor %2d" % (v, dif.mean(), dif.std(ddof=1) / np.sqrt(len(dif)),
              (dif > .01).sum(), (dif < -.01).sum()), flush=True)


if __name__ == "__main__":
    main()
