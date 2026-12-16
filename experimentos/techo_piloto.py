"""Piloto del techo: sigue a IR-BPP original y, cada --cada objetos, juega M futuros
desde los K mejores candidatos. Guarda las matrices para saber cuanto se puede ganar.

Se lanza como evaluate_a5.py (correr_tramos.sh con SCRIPT=...). No cambia las decisiones.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import a5.rollout as ro  # noqa: E402

CADA = int(os.environ.get("CADA", "4"))
original = ro.choose_rollout


def medir(env, dqn, state, mask, args, cfg, rng, stats=None, log=None):
    if ro._base_env(env).item_idx % CADA == CADA // 2:
        original(env, dqn, state, mask, args, cfg, rng, stats, log)
    q = ro.q_values(dqn, state, mask)
    return int(q.argmax().item())


ro.choose_rollout = medir
import evaluate_a5  # noqa: E402

evaluate_a5.main()
