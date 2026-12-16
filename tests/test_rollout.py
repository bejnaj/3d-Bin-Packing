"""Jugar futuros no cambia la caja real ni depende del objeto real que viene.

    CUDA_VISIBLE_DEVICES= python tests/test_rollout.py --k 3 --rollouts 2 --episodes 1 --start-index 41 \
        --name prueba_rollout (y los mismos argumentos de IR-BPP que evaluate_a5.py)
"""
import os
import sys

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import a5.rollout as ro  # noqa: E402


def foto(env):
    b = ro._base_env(env)
    pos = [np.r_[p.getBasePositionAndOrientation(o)[0], p.getBasePositionAndOrientation(o)[1],
                 p.getDynamicsInfo(o, -1)[0]] for o in b.interface.objs]
    return {"cuerpos": np.array([p.getNumBodies()] + list(b.interface.objs)), "poses": np.array(pos),
            "mapa": b.space.heightmapC.copy(), "cand": b.candidates.copy(), "item": np.array(b.next_item_ID),
            "cola": np.array(b.item_creator.item_list), "indice": np.array(b.item_creator.item_index),
            "vec": b.item_vec.copy(), "idx": np.array(b.item_idx), "azar": np.random.get_state()[1].copy()}


n = {"ok": 0}


def probar(env, dqn, state, mask, args, cfg, rng, stats=None, log=None):
    q = ro.q_values(dqn, state, mask)
    b = ro._base_env(env)
    if b.item_idx in (3, 10, 18):
        cands = ro.top_k_candidates(q, env, 3, "q")
        fut = [ro.sample_items(env, rng, 100) for _ in range(2)]
        antes = foto(env)
        r1 = ro.rollout_returns(env, dqn, args, cands, fut)
        despues = foto(env)
        for k in antes:
            assert np.array_equal(antes[k], despues[k]), "cambio: " + k
        # Con otros objetos reales por delante, el resultado es el mismo.
        real = list(b.item_creator.item_set)
        b.item_creator.item_set[b.item_creator.item_index:] = [0] * (len(real) - b.item_creator.item_index)
        r2 = ro.rollout_returns(env, dqn, args, cands, fut)
        b.item_creator.item_set[:] = real
        print("paso", b.item_idx, (100 * r1).round(1).tolist(), (100 * r2).round(1).tolist())
        n["ok"] += 1
        n["dif"] = n.get("dif", 0) + int(not np.allclose(r1, r2))
    return int(q.argmax().item())


ro.choose_rollout = probar
import evaluate_a5  # noqa: E402

evaluate_a5.main()
assert n["ok"] >= 2
print("OK: la caja real queda intacta en", n["ok"], "pasos; repeticiones distintas:", n["dif"])
