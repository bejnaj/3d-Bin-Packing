"""Prueba que rotate_state gira bien la caja, con Kitchen real (sin simular).

    python tests/test_rotate_state.py
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from a5.lookahead import rotate_state  # noqa: E402

os.chdir(os.path.join(ROOT, "IR-BPP"))
sys.path.insert(0, os.getcwd())
sys.argv = ["x", "--dataset", "kitchen", "--selectedAction", "500", "--resolutionA", "0.02",
            "--resolutionH", "0.01", "--evaluate"]
from arguments import get_args  # noqa: E402

args = get_args()
W, CELL = 0.32, 0.02
rng = np.random.RandomState(0)


def footprint(item, cand):
    """Rectangulo (x0, y0, x1, y1) que ocupa el candidato, en metros."""
    e = args.shapeDict[item][int(cand[0])].extents
    x, y = cand[1] * CELL, cand[2] * CELL
    return np.array([x, y, x + e[0], y + e[1]])


for item in list(args.shapeDict)[:40]:
    cand = np.zeros((500, 5))
    for i in range(300):
        r = rng.randint(8)
        e = args.shapeDict[item][r].extents
        cand[i] = [r, rng.randint(int((W - e[0]) / CELL) + 1), rng.randint(int((W - e[1]) / CELL) + 1),
                   rng.rand() * 0.3, 1]
    hm = rng.rand(32, 32)
    env = SimpleNamespace(shapeDict=args.shapeDict, next_item_ID=item, resolutionAct=CELL, rangeY_A=16,
                          space=SimpleNamespace(heightmapC=hm))
    vec = np.concatenate([cand.reshape(-1), [item], np.zeros(8), hm.reshape(-1)])
    s0 = torch.tensor(vec, dtype=torch.float32).reshape(1, -1)
    s1 = rotate_state(env, s0, args)
    c1, h1 = s1[0, :2500].reshape(500, 5).numpy(), s1[0, -1024:].reshape(32, 32).numpy()
    # Punto (x, y) -> (W - y, x): mapa y huella del objeto giran igual.
    for a, b in rng.randint(32, size=(20, 2)):
        assert abs(h1[31 - b, a] - hm[a, b]) < 1e-6
    for i in range(300):
        x0, y0, x1, y1 = footprint(item, cand[i])
        assert np.allclose(footprint(item, c1[i]), [W - y1, x0, W - y0, x1], atol=1e-5)
        # La forma del giro nuevo tambien es la girada, no solo su tamano.
        a = args.shapeDict[item][int(cand[i, 0])].vertices
        b = args.shapeDict[item][int(c1[i, 0])].vertices
        g = np.c_[-a[:, 1], a[:, 0], a[:, 2]]
        assert np.allclose(g - g.min(0), b - b.min(0), atol=1e-5)
    assert np.array_equal(c1[300:], cand[300:]) and np.allclose(c1[:, 3:], cand[:, 3:])
    assert torch.equal(s1[0, 2500:2509], s0[0, 2500:2509])
    s4 = s1
    for _ in range(3):
        s4 = rotate_state(env, s4, args)
    assert torch.allclose(s4, s0, atol=1e-5), "4 giros no devuelven el estado original"
print("OK: mapa, candidatos y formas giran juntos; 4 giros vuelven al inicio")
