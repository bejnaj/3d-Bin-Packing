"""Kitchen sin fisica: nota = Q + w x hundimiento (cm), pareado con IR-BPP (w=0) en las mismas cajas.
  python experimentos/geometria/barrido_hundido.py DESDE HASTA PROCESOS w1 w2 ..."""
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aprender_q as A  # noqa: E402
import diag_candidatos as D  # noqa: E402


def caja(t):
    w, seq = t
    W, env, torch = A.W, A.W["env"], A.W["torch"]
    if env.unwrapped.interface is not None:
        env.unwrapped.interface.close()
        env.unwrapped.interface = None
    torch.manual_seed(seq)
    np.random.seed(seq)
    state, done, b = env.reset(index=seq), False, env.unwrapped
    while not done:
        st = torch.FloatTensor(state).reshape((1, -1)).to(W["args"].device)
        q = W["q"](W["dqn"], st, W["mask"](st, W["args"], 1)).cpu().numpy().astype(np.float64)
        a = int(np.argmax(q))
        idx = np.flatnonzero(np.isfinite(q))
        if w != 0 and len(idx):
            h = D.hundido(b, b.candidates[idx, :3].astype(int)).astype(np.float64)
            s = q[idx] + w * np.where(h < 0, 0, h)
            a = int(idx[np.argmax(s)])
        state, _, done, _ = env.step(a)
    return 100 * b.get_ratio()


def main():
    d, h, p = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    ws = [0.0] + [float(x) for x in sys.argv[4:]]
    seqs = list(range(d, h + 1))
    pool = mp.get_context("spawn").Pool(p, A.iniciar, ("kitchen", "resultados/geometria/kitchen.bin"))
    U = {w: np.array(pool.map(caja, [(w, s) for s in seqs], chunksize=1)) for w in ws}
    out = os.path.join(A.ROOT, "resultados", "geoq_kitchen", "barrido_hundido_%d_%d.csv" % (d, h))
    with open(out, "w") as f:
        f.write("w," + ",".join(map(str, seqs)) + "\n")
        for w in ws:
            f.write("%g," % w + ",".join("%.4f" % x for x in U[w]) + "\n")
    print("IR-BPP %.2f" % U[0].mean())
    for w in ws[1:]:
        dif = U[w] - U[0]
        print("w %+6.3f  %+5.2f +- %.2f  mejor %2d peor %2d" % (w, dif.mean(), dif.std(ddof=1) / np.sqrt(len(dif)),
                                                        (dif > .01).sum(), (dif < -.01).sum()), flush=True)


if __name__ == "__main__":
    main()
