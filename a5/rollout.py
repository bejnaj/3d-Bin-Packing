"""Mirar varios pasos: jugar la caja hasta el final desde cada candidato.

Para cada uno de los K mejores candidatos de la red se simulan M futuros: se pone el
candidato, despues objetos AL AZAR colocados por la red, y se mide cuanto volumen mas
entra hasta que algo no cabe. Se elige el candidato con mejor promedio.

No usa los objetos reales que vienen: los futuros se sortean con la distribucion de
entrenamiento de IR-BPP (RandomCateCreator: un tercio por categoria). Los M futuros son
los mismos para todos los candidatos de una decision, para compararlos con menos ruido.
"""

import math
import time

import numpy as np
import torch

from a5.lookahead import (_base_env, fast_trial, free_state, q_values, restore_state, save_state,
                          top_k_candidates)

CATEGORIES = {"objects": 0.34, "concave": 0.33, "board": 0.33}


def sample_items(env, rng, n):
    """n objetos al azar, con el mismo sorteo que usa IR-BPP para entrenar."""
    env = _base_env(env)
    by_cat = {}
    for k, path in env.dicPath.items():
        by_cat.setdefault(path.split("/")[0], []).append(k)
    if set(by_cat) != set(CATEGORIES):  # otros datasets: uniforme sobre los objetos
        ids = sorted(env.dicPath.keys())
        return [ids[rng.randint(len(ids))] for _ in range(n)]
    names = list(CATEGORIES)
    cats = rng.choice(len(names), size=n, p=[CATEGORIES[c] for c in names])
    return [by_cat[names[c]][rng.randint(len(by_cat[names[c]]))] for c in cats]


def play_future(env, dqn, args, action, future, horizon=0, max_steps=100):
    """Pone `action` y luego los objetos de `future` con la red.

    Devuelve (volumen agregado como fraccion de la caja, objetos puestos). Con horizon > 0
    corta tras esos objetos y suma el valor de la red para el estado final.
    Deja el entorno modificado: el que llama debe restaurarlo.
    """
    from tools import get_mask_from_state  # import diferido: vive en IR-BPP

    base = _base_env(env)
    creator = base.item_creator
    total, placed = 0.0, 0
    for nxt in future:
        # La cola queda con el objeto actual y el sorteado: el real nunca se ve.
        creator.item_list[:] = [base.next_item_ID, nxt]
        with fast_trial(env, True, max_steps):
            obs, reward, done, info = base.step(action)
        assert done or base.next_item_ID == nxt
        if done:
            return total, placed
        total += reward / 10.0
        placed += int(info.get("Valid", True))
        state = torch.FloatTensor(obs).reshape((1, -1)).to(args.device)
        mask = get_mask_from_state(state, args, args.bufferSize)
        q = q_values(dqn, state, mask)
        action = int(torch.argmax(q).item())
        if horizon > 0 and placed >= horizon:
            best = float(q[action].item())
            return total + (max(best, 0.0) / 10.0 if math.isfinite(best) else 0.0), placed
    return total, placed


def rollout_returns(env, dqn, args, cands, futures, horizon=0, max_steps=100):
    """Matriz (candidatos, futuros) con el volumen que se agrega desde ahora."""
    np_state = np.random.get_state()  # la red sortea puntos con np.random: no alterar la corrida real
    out = np.zeros((len(cands), len(futures)))
    try:
        for j, future in enumerate(futures):
            for i, action in enumerate(cands):
                snap = save_state(env)
                try:
                    out[i, j], _ = play_future(env, dqn, args, action, future, horizon, max_steps)
                finally:
                    restore_state(env, snap)
                    free_state(snap)
    finally:
        np.random.set_state(np_state)
    return out


def choose(returns, min_t=0.0):
    """Fila elegida. La 0 es la de la red; se cambia solo si la mejora promedio de otra
    supera min_t veces su error estandar (diferencias pareadas por futuro)."""
    diff = returns - returns[0]
    mean = diff.mean(1)
    m = returns.shape[1]
    se = diff.std(1, ddof=1) / math.sqrt(m) if m > 1 else np.zeros(len(mean))
    ok = mean > min_t * se
    ok[0] = True
    return int(np.argmax(np.where(ok, mean, -np.inf)))


def choose_rollout(env, dqn, state, mask, args, cfg, rng, stats=None, log=None):
    """Como choose_action, pero mirando varios pasos."""
    q = q_values(dqn, state, mask)
    best_q = int(torch.argmax(q).item())
    cands = top_k_candidates(q, env, int(cfg["k"]), "q")
    if len(cands) < 2:
        return best_q
    t0 = time.perf_counter()
    futures = [sample_items(env, rng, 100) for _ in range(int(cfg["rollouts"]))]
    ret = rollout_returns(env, dqn, args, cands, futures, int(cfg.get("rollout_horizon", 0)),
                          int(cfg.get("trial_max_steps", 0)) or 100)
    action = cands[choose(ret, float(cfg.get("rollout_min_t", 0.0)))]
    if stats is not None:
        stats["trials"] = stats.get("trials", 0) + ret.size
        stats["search_time"] = stats.get("search_time", 0.0) + time.perf_counter() - t0
        stats["changed"] = stats.get("changed", 0) + int(action != best_q)
    if log is not None:
        log.append({"item_id": int(_base_env(env).next_item_ID), "step": int(_base_env(env).item_idx),
                    "cands": cands, "q": [float(q[a]) for a in cands], "returns": ret,
                    "best_q_action": best_q, "chosen_action": action,
                    "state": state.cpu().numpy().astype(np.float32).reshape(-1)})
    return action
