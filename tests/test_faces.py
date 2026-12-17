"""Revisa las poses nuevas de a5/faces.py y que ofrecer solo la pose dada sea igual a IR-BPP.
Uso (raiz): CUDA_VISIBLE_DEVICES= python tests/test_faces.py     (la primera vez calcula las poses: unos minutos)
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import a5.faces as F  # noqa: E402
import evaluate_a5  # noqa: E402

OP = ("--k 1 --episodes 1 --start-index 43 --only-simulate-current --dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt "
      "--samplePointsNum 1024 --selectedAction 500 --resolutionA 0.02 --resolutionH 0.01 --name ").split()
original = F.add_faces


def solo_dada(args, pmin):
    faces = original(args, pmin)
    n, peor, vol, partes, medidas = 0, 0.0, 0.0, 0, 0
    for k, ids in faces.items():
        for j in ids[1:]:
            n += 1
            m0, m = args.shapeDict[k][0], args.shapeDict[j][0]
            vol = max(vol, abs(m.volume / m0.volume - 1))
            c = args.shapeArray[j].numpy()  # la nube que ve la red debe medir lo mismo que la malla que se simula
            # Solo si la nube original calza: en 50 tazones y tazas el dataset la trae ~17 % mas grande que la malla.
            if np.abs(np.ptp(args.shapeArray[k].numpy(), axis=0) - m0.extents).max() < 0.004:
                medidas += 1
                peor = max(peor, np.abs(np.ptp(c, axis=0) - m.extents).max())
            obj = [open(os.path.join(args.objPath, x)).read().count("\no ") for x in
                   (F.torch.load(args.dicPath)[k], F.torch.load(args.dicPath)[j])] if n % 40 == 1 else (0, 0)
            assert obj[0] == obj[1]; partes += obj[0] > 0
    print("poses nuevas %d; volumen cambia a lo mas %.1e; nube vs malla %.4f m (%d poses); partes iguales en %d" % (n, vol, peor, medidas, partes))
    assert vol < 1e-4 and peor < 0.006 and medidas > 50 and partes > 5
    return {k: [k] for k in faces}


def correr(*extra):
    import gym
    gym.envs.registry.env_specs.pop("Physics-v0", None)  # se registra de nuevo en cada corrida
    sys.argv = [sys.argv[0]] + OP + list(extra)
    evaluate_a5.main(); os.chdir(ROOT)


def leer(n):
    return open(os.path.join(ROOT, "resultados", n, "episodios.csv")).read().split("\n")[1].split(",")[:3]


correr("prueba_caras_E0")
F.add_faces = solo_dada
correr("prueba_caras_dada", "--faces", "q")
assert leer("prueba_caras_E0") == leer("prueba_caras_dada"), (leer("prueba_caras_E0"), leer("prueba_caras_dada"))
print("solo la pose dada = IR-BPP:", leer("prueba_caras_dada"))
F.add_faces = original
for modo in ("q", "low"):
    correr("prueba_caras_" + modo, "--faces", modo, "--rescue", "32")
    print(modo, leer("prueba_caras_" + modo))
import resource  # noqa: E402
print("TODO BIEN; memoria maxima %.1f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
