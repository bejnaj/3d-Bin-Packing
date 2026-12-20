"""Aprender pesos para nota = Q de IR-BPP + suma(pesos x 13 medidas), sin fisica, con CEM.

Las cajas de aprendizaje salen de test_sequence.pt desde la 5001 (las evaluaciones usan 1-200 y 1001-1060).
Guarda el estado en cada vuelta: si se corta, relanzar con los mismos argumentos y retoma.

  python experimentos/geometria/aprender_q.py DATOS SALIDA [--vueltas 25 --poblacion 24 --cajas 24 --procesos 4]
  python experimentos/geometria/aprender_q.py DATOS SALIDA --probar 1001 1060 --pesos w1 ... w13   (0 = IR-BPP)
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IRBPP = os.path.join(ROOT, "IR-BPP")
GIROS = {"kitchen": 8, "blockout": 4, "general": 8, "abc": 8}
W = {}
ESCALA = np.array([0.136, 0.136, 0.469, 0.468, 0.17, 0.167, 0.063, 0.181, 0.388, 0.127, 0.059, 0.144, 0.102])


def iniciar(datos, bin_geo, fisica=False):
    os.chdir(IRBPP)
    sys.path[:0] = [IRBPP, ROOT]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.argv = ["x", "--dataset", datos, "--resolutionRot", str(GIROS[datos]),
                "--locmodel", os.path.join(IRBPP, "models", datos + "_online.pt"), "--device", "0",
                "--samplePointsNum", "1024", "--selectedAction", "500", "--resolutionA", "0.02",
                "--resolutionH", "0.01", "--evaluate"]
    import gym
    import pybullet
    import torch
    from agent import Agent
    import arguments
    from arguments import get_args

    def nubes_f32(shapeDict, a):  # = tools.shapeProcessing en float32 (la red la pasa a float32 igual): mitad de memoria
        d = torch.load(a.dicPath)
        out = np.zeros((len(d), 100000, 3), dtype=np.float32)
        for i in d.keys():
            out[i] = np.load(os.path.join(a.pointCloud, d[i][0:-4] + ".npz"))["points"][0:100000]
        return out

    arguments.shapeProcessing = nubes_f32
    from tools import get_mask_from_state, registration_envs
    from environment.physics0.Interface import Interface
    from a5.geoq import GeoQ
    from a5.lookahead import q_values

    def no_physics(self, givenId=None, **kw):  # igual que evaluate_a5.py --physics none
        pybullet.changeDynamics(givenId, -1, mass=0.0)
        pybullet.performCollisionDetection()
        return True, True

    if not fisica:  # fisica=True: fisica original de IR-BPP
        Interface.simulateToQuasistatic = no_physics
    elif fisica == "fast":  # = evaluate_a5.py --physics fast (LCP_SI, 50 iteraciones)
        original_init = Interface.__init__

        def fast_init(self, *a, **kw):
            original_init(self, *a, **kw)
            pybullet.setPhysicsEngineParameter(constraintSolverType=pybullet.CONSTRAINT_SOLVER_LCP_SI,
                                               numSolverIterations=50, globalCFM=0.0001)

        Interface.__init__ = fast_init
    registration_envs()
    args = get_args()
    args.only_simulate_current = getattr(args, "only_simulate_current", False)
    args.elementWise = getattr(args, "elementWise", False)
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    env = gym.make(args.envName, args=args)
    args.action_space = env.action_space.n
    args.level, args.model = "location", args.locmodel
    dqn = Agent(args)
    dqn.online_net.eval()
    W.update(env=env, dqn=dqn, args=args, torch=torch, mask=get_mask_from_state, q=q_values,
             geo=GeoQ(os.path.join(ROOT, bin_geo)))


def caja(tarea):
    w, seq = tarea
    env, torch = W["env"], W["torch"]
    W["geo"].set_weights([1.0] + list(w))
    if env.unwrapped.interface is not None:  # PyBullet de cero en cada caja, como evaluate_a5.py
        env.unwrapped.interface.close()
        env.unwrapped.interface = None
    torch.manual_seed(seq)
    np.random.seed(seq)  # IR-BPP sortea los puntos de cada objeto con np.random
    state, done, n, b = env.reset(index=seq), False, 0, env.unwrapped
    assert b.interface is not None
    while not done:
        st = torch.FloatTensor(state).reshape((1, -1)).to(W["args"].device)
        q = W["q"](W["dqn"], st, W["mask"](st, W["args"], 1)).cpu().numpy().astype(np.float64)
        state, _, done, _ = env.step(W["geo"].choose(b, q))
        n += 1
    return b.get_ratio(), n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datos")
    p.add_argument("salida")
    p.add_argument("--vueltas", type=int, default=25)
    p.add_argument("--poblacion", type=int, default=24)
    p.add_argument("--cajas", type=int, default=24)
    p.add_argument("--elite", type=float, default=0.25)
    p.add_argument("--sigma", type=float, default=1.0,
                   help="Desviacion inicial: cada medida mueve la nota tanto como varia Q entre candidatos x sigma")
    p.add_argument("--procesos", type=int, default=4)
    p.add_argument("--desde", type=int, default=5001)
    p.add_argument("--probar", type=int, nargs=2, default=None)
    p.add_argument("--pesos", type=float, nargs=13, default=None)
    a = p.parse_args()
    salida = os.path.join(ROOT, a.salida)
    os.makedirs(salida, exist_ok=True)
    bin_geo = "resultados/geometria/%s.bin" % a.datos
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(a.procesos, iniciar, (a.datos, bin_geo))

    if a.probar:
        w = a.pesos or [0.0] * 13
        seqs = list(range(a.probar[0], a.probar[1] + 1))
        t0 = time.time()
        r = pool.map(caja, [(w, s) for s in seqs], chunksize=1)
        u = 100 * np.array([x[0] for x in r])
        with open(os.path.join(salida, "probar_%d_%d.csv" % tuple(a.probar)), "w") as f:
            f.write("secuencia,utilizacion,objetos\n")
            for s, (x, n) in zip(seqs, r):
                f.write("%d,%.6f,%d\n" % (s, x, n))
        print("%d cajas: %.2f +- %.2f %%, %.1f objetos, %.2f s/caja (con %d procesos)" % (
            len(u), u.mean(), u.std(ddof=1) / np.sqrt(len(u)), np.mean([x[1] for x in r]),
            (time.time() - t0) / len(u), a.procesos), flush=True)
        return

    est = os.path.join(salida, "cem.json")
    if os.path.exists(est):
        with open(est) as f:
            S = json.load(f)
    else:
        # Kitchen, 121 decisiones: Q varia 0,112 entre candidatos; las medidas, ESCALA (medianas).
        S = {"vuelta": 0, "media": [0.0] * 13, "sigma": (a.sigma * 0.112 / ESCALA).tolist(), "historia": []}
    rng = np.random.RandomState(1234)
    while S["vuelta"] < a.vueltas:
        g = S["vuelta"]
        rng = np.random.RandomState(1000 + g)  # misma vuelta = mismos pesos al retomar
        m, s = np.array(S["media"]), np.array(S["sigma"])
        pob = m + s * rng.randn(a.poblacion, 13)
        pob[0] = m  # la media actual se mide tambien
        seqs = list(range(a.desde + g * a.cajas, a.desde + (g + 1) * a.cajas))
        t0 = time.time()
        r = pool.map(caja, [(list(w), q) for w in pob for q in seqs], chunksize=2)
        u = 100 * np.array([x[0] for x in r]).reshape(a.poblacion, a.cajas)
        base = None
        if g == 0 or (g + 1) % 5 == 0:  # IR-BPP en las mismas cajas, para comparar
            rb = pool.map(caja, [([0.0] * 13, q) for q in seqs], chunksize=1)
            base = 100 * float(np.mean([x[0] for x in rb]))
        fit = u.mean(1)
        e = np.argsort(-fit)[: max(2, int(a.elite * a.poblacion))]
        S["media"] = pob[e].mean(0).tolist()
        S["sigma"] = (pob[e].std(0) + 0.02 * 0.112 / ESCALA).tolist()
        S["historia"].append({"vuelta": g, "media_actual": float(fit[0]), "mejor": float(fit[e[0]]),
                              "elite": float(fit[e].mean()), "irbpp": base, "seg": time.time() - t0})
        S["vuelta"] = g + 1
        tmp = est + ".tmp"
        with open(tmp, "w") as f:
            json.dump(S, f)
        os.replace(tmp, est)
        print("vuelta %2d  media %.2f  mejor %.2f  elite %.2f  IR-BPP %s  %.0f s" % (
            g, fit[0], fit[e[0]], fit[e].mean(), "-" if base is None else "%.2f" % base, time.time() - t0),
            flush=True)
    print("PESOS " + " ".join("%.5f" % x for x in S["media"]), flush=True)


if __name__ == "__main__":
    main()
