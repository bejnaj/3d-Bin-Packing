"""Kitchen sin fisica: elegir por la cola de la distribucion de retorno de la red (CVaR) en vez del promedio.
  python experimentos/geometria/barrido_riesgo.py DESDE HASTA PROCESOS a1 a2 ...   a<0: peor |a| (pesimista); a>0: mejor a."""
import math
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aprender_q as A  # noqa: E402


def nota(p, z, a):
    """p: (A, atomos) probabilidades; z: soporte. CVaR de la cola pedida."""
    if a == 0:
        return p @ z
    if a > 0:  # cola alta = cola baja del soporte invertido
        p, z = p[:, ::-1], z[::-1]
    al = abs(a)
    c = np.cumsum(p, 1)
    w = np.clip(np.minimum(c, al) - np.concatenate([np.zeros((len(p), 1)), np.minimum(c[:, :-1], al)], 1), 0, None)
    return (w @ z) / al


def caja(t):
    a_r, seq = t
    W, env, torch = A.W, A.W["env"], A.W["torch"]
    if env.unwrapped.interface is not None:
        env.unwrapped.interface.close()
        env.unwrapped.interface = None
    torch.manual_seed(seq)
    np.random.seed(seq)
    state, done, b, dqn = env.reset(index=seq), False, env.unwrapped, W["dqn"]
    z = dqn.support.cpu().numpy().astype(np.float64)
    while not done:
        st = torch.FloatTensor(state).reshape((1, -1)).to(W["args"].device)
        mask = W["mask"](st, W["args"], 1)
        with torch.no_grad():
            p = dqn.online_net(st)[0].cpu().numpy().astype(np.float64)
        s = nota(p, z, a_r)
        s[(mask[0].cpu().numpy() == 0)] = -math.inf
        state, _, done, _ = env.step(int(np.argmax(s)))
    return 100 * b.get_ratio()


def main():
    d, h, pr = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    als = [0.0] + [float(x) for x in sys.argv[4:]]
    seqs = list(range(d, h + 1))
    pool = mp.get_context("spawn").Pool(pr, A.iniciar, ("kitchen", "resultados/geometria/kitchen.bin"))
    U = {a: np.array(pool.map(caja, [(a, s) for s in seqs], chunksize=1)) for a in als}
    print("promedio (IR-BPP) %.2f" % U[0].mean())
    for a in als[1:]:
        dif = U[a] - U[0]
        print("%-10s %+5.2f +- %.2f  mejor %2d peor %2d" % (("peor %g" if a < 0 else "mejor %g") % abs(a), dif.mean(),
              dif.std(ddof=1) / np.sqrt(len(dif)), (dif > .01).sum(), (dif < -.01).sum()), flush=True)


if __name__ == "__main__":
    main()
