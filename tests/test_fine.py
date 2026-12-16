"""Las notas de los candidatos originales deben ser iguales a las de IR-BPP, y un candidato
original calificado como "nuevo" debe recibir su misma nota.
Uso (raiz): CUDA_VISIBLE_DEVICES= python tests/test_fine.py
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import a5.fine_candidates as fc  # noqa: E402
import evaluate_a5  # noqa: E402
sys.argv = [sys.argv[0]] + ("--k 1 --fine --rescue 32 --episodes 1 --start-index 43 --name prueba_test_fina "
    "--dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt --device 0 --samplePointsNum 1024 "
    "--selectedAction 500 --resolutionA 0.02 --resolutionH 0.01").split()
res = {"n": 0, "dif_q_original": 0.0, "dif_q_como_nuevo": 0.0, "dif_altura": 0.0}
original = fc.fine_step


def check(env, dqn, state, mask, args, stats, log=None):
    from a5.lookahead import q_values
    b = fc._base_env(env)
    ok = np.flatnonzero(mask[0].numpy() > 0)
    if len(ok):
        rows = state[0, :2500].reshape(500, 5).numpy()[ok, :4].astype(float)
        rows[:, 1:3] *= 2
        rng = np.random.get_state()
        q = q_values(dqn, state, mask); np.random.set_state(rng)
        q0, q1 = fc.joint_q(dqn, state, mask, rows, args); np.random.set_state(rng)
        res["n"] += 1
        res["dif_q_original"] = max(res["dif_q_original"], float((q - q0)[ok].abs().max()))
        res["dif_q_como_nuevo"] = max(res["dif_q_como_nuevo"], float((q[ok] - q1).abs().max()))
        for r, x, y, z in fc.fine_candidates(env)[:50]:
            size = b.space.shotInfo[b.next_item_ID][int(r)][1]
            x, y = int(x), int(y)
            h = b.space.heightmapC[x:x + size.shape[0], y:y + size.shape[1]]
            z2 = np.max((h - size) * b.space.shotInfo[b.next_item_ID][int(r)][3])
            res["dif_altura"] = max(res["dif_altura"], abs(z - z2))
    return original(env, dqn, state, mask, args, stats, log)


fc.fine_step = check
evaluate_a5.main()
print(res)
