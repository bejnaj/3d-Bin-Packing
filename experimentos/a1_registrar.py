"""A1: corre IR-BPP original guardando el estado de la caja antes de cada objeto.

Mismos argumentos que evaluate_a5.py (con --k 1). Guarda
resultados/<nombre>/estados/seq_XXXX.pkl.gz con, por decision: objeto que viene,
mapa de alturas, posiciones factibles y pose de cada objeto puesto. La ultima
decision de cada secuencia es la caja final con el objeto que ya no cupo.
"""

import atexit
import gzip
import os
import pickle
import sys

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import a5.lookahead as lookahead  # noqa: E402
import evaluate_a5  # noqa: E402

args, _ = evaluate_a5.parse_a5_args()
if args.k != 1 or not args.name:
    raise SystemExit("Usar con --k 1 y --name")
OUT = os.path.join(ROOT, "resultados", args.name, "estados")
os.makedirs(OUT, exist_ok=True)

original = lookahead.choose_action
now = {"interface": None, "seq": args.start_index - 1, "steps": []}


def dump():
    if now["steps"]:
        path = os.path.join(OUT, "seq_{:04d}.pkl.gz".format(now["seq"]))
        with gzip.open(path, "wb") as f:
            pickle.dump({"secuencia": now["seq"], "decisiones": now["steps"]}, f)
        now["steps"] = []


def choose_and_record(env, dqn, state, mask, a, cfg, rng, stats=None, **kw):
    base = lookahead._base_env(env)
    if base.interface is not now["interface"]:  # caja nueva = secuencia nueva
        dump()
        now["interface"] = base.interface
        now["seq"] += 1
    action = original(env, dqn, state, mask, a, cfg, rng, stats, **kw)
    item = int(base.next_item_ID)
    now["steps"].append({
        "item_id": item,
        "item_ratio": float(base.get_item_ratio(item)),
        "ratio": float(base.get_ratio()),
        "n_puestos": int(base.item_idx),
        "puestos": base.item_vec[:base.item_idx, 0].astype(int).tolist(),
        "poses": [p.getBasePositionAndOrientation(b) for b in base.interface.objs],
        "heightmap": base.space.heightmapC.astype(np.float32).copy(),
        "posZmap": base.space.posZmap.astype(np.float32).copy(),
        "factible": base.space.naiveMask.astype(bool).copy(),
        "extents": [np.array(m.extents) for m in
                    (base.shapeDict[item][r] for r in range(len(base.shapeDict[item])))],
        "accion": base.candidates[action].copy(),
    })
    return action


lookahead.choose_action = choose_and_record
atexit.register(dump)
evaluate_a5.main()
