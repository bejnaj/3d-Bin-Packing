"""Revisa a5/clouds.py: corrige solo las 50 nubes que no calzan y no gasta sorteos de la red.
Uso (raiz): CUDA_VISIBLE_DEVICES= python tests/test_clouds.py   (~1 min, no simula)"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "IR-BPP")]
os.chdir(os.path.join(ROOT, "IR-BPP"))
sys.argv = [sys.argv[0]] + ("--evaluate --dataset kitchen --samplePointsNum 1024 --selectedAction 500 "
                            "--resolutionA 0.02 --resolutionH 0.01").split()
from arguments import get_args  # noqa: E402
from a5.clouds import fix_clouds, misfit, TOL  # noqa: E402

args = get_args()
antes, sorteo = np.array(args.shapeArray), np.random.get_state()[1].copy()
r = fix_clouds(args)
ids = [x[0] for x in r]
assert (np.random.get_state()[1] == sorteo).all()
assert len(ids) == 50 and all(106 <= k < 160 for k in ids)
otros = [k for k in range(len(antes)) if k not in ids]
assert (antes[otros] == args.shapeArray[otros]).all() and antes.shape == args.shapeArray.shape
assert all(misfit(args.shapeArray[k], args.shapeDict[k][0]) < TOL for k in range(len(antes)))
assert all(x[4] < 0.0025 and x[4] < x[3] for x in r)
print("BIEN: 50 nubes; distancia media a la malla %.1f -> %.1f mm; giradas: %s" % (
    1e3 * np.mean([x[3] for x in r]), 1e3 * np.mean([x[4] for x in r]), [(x[0], x[1]) for x in r if x[1]]))
