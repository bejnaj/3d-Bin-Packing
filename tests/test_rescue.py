"""La busqueda fina, restringida a 2 cm y 8 giros, debe dar los mismos lugares que IR-BPP,
y soltar un objeto por rescue_step debe dar lo mismo que el step() original.

Uso (raiz del repo): CUDA_VISIBLE_DEVICES= python tests/test_rescue.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import a5.rescue as rs  # noqa: E402
import evaluate_a5  # noqa: E402

sys.argv = [sys.argv[0]] + ("--k 1 --rescue 32 --episodes 1 --start-index 43 --name prueba_test_rescate "
    "--dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt --device 0 --samplePointsNum 1024 "
    "--selectedAction 500 --resolutionA 0.02 --resolutionH 0.01").split()
ANGLE = [0, 8, 16, 24, 4, 12, 20, 28]  # giros de IR-BPP en pasos de 1/32 de vuelta
res = {"iguales": 0, "distintos": 0, "dif_celdas": 0, "dz": 0.0, "pos": [], "extra": []}


def check(env):
    from a5.lookahead import free_state, restore_state, save_state
    b = rs._base_env(env)
    if b.item_idx % 4 == 1 and b.space.naiveMask.sum() > 0:
        found = rs.fine_positions(env, 32)
        mine = {(f[1], f[2] // 2, f[3] // 2): f[0] for f in found if f[1] % 4 == 0 and f[2] % 2 == 0 and f[3] % 2 == 0}
        ref = {(ANGLE[r], x, y): b.space.posZmap[r, x, y] for r, x, y in zip(*np.where(b.space.naiveMask > 0))}
        res["iguales" if set(mine) == set(ref) else "distintos"] += 1
        res["dif_celdas"] += len(set(mine) ^ set(ref))
        res["dz"] = max([res["dz"]] + [abs(mine[k] - ref[k]) for k in set(mine) & set(ref)])
        res["extra"].append((len(ref), len(found)))
        a = int(np.flatnonzero(b.candidates[:, 4] > 0)[0])
        r, x, y = b.candidates[a][:3].astype(int)
        out = []
        for mode in ("irbpp", "rescate"):
            snap = save_state(env)
            z = b.space.posZmap[r, x, y]
            if mode == "irbpp":
                b.step(a)
            else:
                rs.rescue_step(env, (z, ANGLE[r], 2 * x, 2 * y), 32)
            out.append(np.array(b.interface.get_wraped_AABB(b.interface.objs[-1], inner=False)))
            restore_state(env, snap)
            free_state(snap)
        res["pos"].append(float(np.abs(out[0] - out[1]).max()))
    return original(env)


original = rs.needs_rescue
rs.needs_rescue = check
evaluate_a5.main()
print(res)
