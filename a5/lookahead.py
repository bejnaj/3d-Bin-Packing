"""A5: "probar antes de soltar" (busqueda al decidir) sobre IR-BPP.

En cada paso, en vez de ejecutar directamente el candidato con mayor Q:
  1. se toman los K mejores candidatos (por Q de la red, o por altura),
  2. se simula cada uno en PyBullet y se mide como queda el contenedor,
  3. se restaura el estado y se ejecuta el candidato con mejor puntaje.

No se usa informacion de objetos futuros: el puntaje del contenedor se calcula
sin mirar el siguiente objeto real de la secuencia.

Este modulo no modifica el codigo de IR-BPP; trabaja sobre el entorno
`PackingGame` (environment/physics0/binPhy.py) y el `Agent` (agent.py).
"""

import copy
import math
import time

import numpy as np
import pybullet as p
import torch

# ---------------------------------------------------------------------------
# Guardar y restaurar el estado completo del entorno
# ---------------------------------------------------------------------------


def _base_env(env):
    """gym.make puede envolver el entorno; trabajamos sobre el original."""
    return getattr(env, "unwrapped", env)


def save_state(env):
    """Foto del estado: fisica (PyBullet) + estructuras de Python del entorno."""
    env = _base_env(env)
    interface = env.interface
    space = env.space
    creator = env.item_creator

    poses = {}
    for body in interface.objs:
        pos, orn = p.getBasePositionAndOrientation(body)
        lin, ang = p.getBaseVelocity(body)
        poses[body] = (pos, orn, lin, ang)

    try:
        bullet_state = p.saveState()
    except Exception:  # noqa: BLE001 - algunas versiones/modos no lo permiten
        bullet_state = None

    snap = {
        "bullet_state": bullet_state,
        "poses": poses,
        # Interface (listas de cuerpos)
        "objs": list(interface.objs),
        "objsDynamic": list(interface.objsDynamic),
        "meshDict": dict(interface.meshDict),
        # Space (mapa de alturas y candidatos)
        "heightmapC": space.heightmapC.copy(),
        "space_item_idx": getattr(space, "item_idx", 0),
        "scene": list(getattr(space, "scene", [])),
        "posZmap": space.posZmap.copy(),
        "posZValid": space.posZValid.copy(),
        "naiveMask": space.naiveMask.copy() if hasattr(space, "naiveMask") else None,
        # Entorno
        "item_vec": env.item_vec.copy(),
        "item_idx": env.item_idx,
        "packed": copy.deepcopy(env.packed),
        "packedId": list(env.packedId),
        "id": env.id,
        "next_item_ID": env.next_item_ID,
        "next_item_vec": env.next_item_vec.copy(),
        "candidates": None if env.candidates is None else env.candidates.copy(),
        # Cola de objetos (no copiamos todas las secuencias, solo el puntero)
        "item_list": list(creator.item_list),
        "item_index": getattr(creator, "item_index", None),
    }
    return snap


def restore_state(env, snap):
    """Deja el entorno exactamente como estaba en `snap`."""
    env = _base_env(env)
    interface = env.interface
    space = env.space
    creator = env.item_creator

    # 1) Quitar los cuerpos que se agregaron durante la prueba.
    keep = set(snap["objs"])
    for body in set(interface.objs) | set(interface.objsDynamic):
        if body not in keep:
            try:
                p.removeBody(body)
            except Exception:  # noqa: BLE001 - ya pudo haber sido eliminado
                pass

    # 2) Restaurar la fisica de los cuerpos que ya estaban.
    restored = False
    if snap["bullet_state"] is not None:
        try:
            p.restoreState(stateId=snap["bullet_state"])
            restored = True
        except Exception:  # noqa: BLE001 - p.ej. si cambio el numero de cuerpos
            restored = False
    if not restored:
        for body, (pos, orn, lin, ang) in snap["poses"].items():
            p.resetBasePositionAndOrientation(body, pos, orn)
            p.resetBaseVelocity(body, lin, ang)

    interface.objs = list(snap["objs"])
    interface.objsDynamic = list(snap["objsDynamic"])
    interface.meshDict = dict(snap["meshDict"])

    space.heightmapC = snap["heightmapC"].copy()
    space.item_idx = snap["space_item_idx"]
    space.scene = list(snap["scene"])
    space.posZmap[:] = snap["posZmap"]
    space.posZValid[:] = snap["posZValid"]
    if snap["naiveMask"] is not None:
        space.naiveMask = snap["naiveMask"].copy()

    env.item_vec[:] = snap["item_vec"]
    env.item_idx = snap["item_idx"]
    env.packed = copy.deepcopy(snap["packed"])
    env.packedId = list(snap["packedId"])
    env.id = snap["id"]
    env.next_item_ID = snap["next_item_ID"]
    env.next_item_vec[:] = snap["next_item_vec"]
    env.candidates = None if snap["candidates"] is None else snap["candidates"].copy()

    creator.item_list[:] = snap["item_list"]
    if snap["item_index"] is not None:
        creator.item_index = snap["item_index"]


def free_state(snap):
    """Libera la memoria de PyBullet asociada a la foto."""
    if snap.get("bullet_state") is not None:
        try:
            p.removeState(snap["bullet_state"])
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Valores Q y seleccion de candidatos
# ---------------------------------------------------------------------------


def q_values(dqn, state, mask):
    """Valor esperado Q para cada candidato (igual que Agent.act, sin argmax)."""
    with torch.no_grad():
        q = (dqn.online_net(state) * dqn.support).sum(2)  # (1, A)
        if mask is not None:
            q[(1 - mask).bool()] = -math.inf
    return q[0]


def top_k_candidates(q, env, k, rank="q"):
    """Indices de los K candidatos a probar.

    rank="q":      los de mayor Q (lo que usaria IR-BPP).
    rank="height": los mas bajos segun el entorno (columna 3 de candidates);
                   sirve como baseline simple tipo HM con el mismo presupuesto.
    """
    valid = torch.isfinite(q)
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return []
    k = min(k, n_valid)
    if rank == "q":
        return torch.topk(q, k).indices.tolist()
    if rank == "height":
        env = _base_env(env)
        heights = torch.as_tensor(env.candidates[:, 3], dtype=torch.float32, device=q.device)
        heights = torch.where(valid, heights, torch.full_like(heights, math.inf))
        return torch.topk(-heights, k).indices.tolist()
    raise ValueError("rank desconocido: {}".format(rank))


# ---------------------------------------------------------------------------
# Valor del contenedor (sin conocer el siguiente objeto)
# ---------------------------------------------------------------------------


def heightmap_value(env, beta=1.0):
    """Regla simple: contenedor mas bajo y mas parejo = mejor.

    Devuelve un numero <= 0. Usa el mapa de alturas despues de la prueba.
    """
    env = _base_env(env)
    hm = env.space.heightmapC
    h_max = float(env.bin_dimension[2])
    mean_h = float(hm.mean()) / h_max
    rough = (np.abs(np.diff(hm, axis=0)).mean() + np.abs(np.diff(hm, axis=1)).mean()) / h_max
    return -(mean_h + beta * rough)


def sampled_q_value(env, dqn, args, rng, n_samples=3):
    """Promedio del mejor Q de la red para objetos al azar del dataset.

    Estima que tan bueno quedo el contenedor para "un objeto tipico", sin
    mirar el objeto real que viene. Modifica next_item_ID y los candidatos del
    entorno: llamar solo dentro de una prueba que luego se restaura.
    """
    from tools import get_mask_from_state  # import diferido: vive en IR-BPP

    env = _base_env(env)
    ids = list(env.shapeDict.keys())
    values = []
    for _ in range(n_samples):
        env.next_item_ID = ids[rng.randint(len(ids))]
        obs = env.cur_observation(genItem=False)
        state = torch.FloatTensor(obs).reshape((1, -1)).to(args.device)
        mask = get_mask_from_state(state, args, args.bufferSize)
        q = q_values(dqn, state, mask)
        if torch.isfinite(q).any():
            values.append(float(q[torch.isfinite(q)].max().item()))
        else:
            values.append(0.0)  # no cabe: el contenedor quedo "lleno" para ese objeto
    return float(np.mean(values)) if values else 0.0


# ---------------------------------------------------------------------------
# A5: elegir con busqueda al decidir
# ---------------------------------------------------------------------------


def choose_action(env, dqn, state, mask, args, cfg, rng, stats=None):
    """Devuelve el indice de candidato a ejecutar.

    cfg: dict con
      k            cuantos candidatos probar (1 = IR-BPP original)
      rank         "q" o "height"
      value        "none", "heightmap" o "q"
      beta         peso de la rugosidad en "heightmap"
      samples      objetos al azar para "q"
      force_trial  si True, simula aunque k=1 (prueba de sanidad de restore)
    """
    q = q_values(dqn, state, mask)
    k = int(cfg.get("k", 1))
    best_q_action = int(torch.argmax(q).item())

    if k <= 1 and not cfg.get("force_trial", False):
        return best_q_action

    cands = top_k_candidates(q, env, k, cfg.get("rank", "q"))
    if not cands:
        return best_q_action

    gamma = float(getattr(args, "discount", 0.99))
    best_action, best_score = cands[0], -math.inf
    t0 = time.perf_counter()

    for action in cands:
        snap = save_state(env)
        try:
            # Paso sobre el entorno base: los envoltorios de gym no deben contar las pruebas.
            _, reward, done, info = _base_env(env).step(action)
            if done:
                # El objeto no cabe (supera la altura): termina el episodio.
                score = -1e6 + reward
            else:
                value_mode = cfg.get("value", "heightmap")
                if value_mode == "none":
                    v = 0.0
                elif value_mode == "heightmap":
                    # Escala comparable a la recompensa (10 x fraccion de volumen).
                    v = 10.0 * heightmap_value(env, cfg.get("beta", 1.0))
                elif value_mode == "q":
                    v = sampled_q_value(env, dqn, args, rng, cfg.get("samples", 3))
                else:
                    raise ValueError("value desconocido: {}".format(value_mode))
                score = reward + gamma * v
        finally:
            restore_state(env, snap)
            free_state(snap)

        if score > best_score:
            best_action, best_score = action, score

    if stats is not None:
        stats["trials"] = stats.get("trials", 0) + len(cands)
        stats["search_time"] = stats.get("search_time", 0.0) + (time.perf_counter() - t0)
        stats["changed"] = stats.get("changed", 0) + int(best_action != best_q_action)
    return best_action
