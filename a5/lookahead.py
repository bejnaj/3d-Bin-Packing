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

import contextlib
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
# Prueba rapida: congelar lo ya puesto y simular pocos pasos
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def fast_trial(env, freeze=False, max_steps=0):
    """Dentro del `with`, step() simula una version abreviada de la fisica.

    freeze:    los objetos ya puestos quedan fijos (masa 0); solo se mueve el nuevo.
    max_steps: tope de pasos de simulacion (0 = simulacion completa de IR-BPP).

    Solo para pruebas: salir del `with` antes de restore_state y del soltado real.
    """
    interface = _base_env(env).interface
    masses = {}
    if freeze:
        masses = {b: p.getDynamicsInfo(b, -1)[0] for b in interface.objs}
        for b in masses:
            p.changeDynamics(b, -1, mass=0.0)

    def short_simulation(givenId=None, linearTol=0.001, angularTol=0.001, **_):
        # Mismos criterios que simulateToQuasistatic, revisados cada 10 pasos.
        n = 0
        while n < max_steps:
            for _i in range(min(10, max_steps - n)):
                p.stepSimulation()
            n += 10
            lo, hi = interface.get_wraped_AABB(givenId)
            mid = (np.asarray(lo) + np.asarray(hi)) / 2
            if mid[0] <= 0 or mid[0] >= interface.bin[0] or mid[1] <= 0 \
                    or mid[1] >= interface.bin[1] or mid[2] <= 0:
                return True, False
            lin, ang = p.getBaseVelocity(givenId)
            if np.dot(lin, lin) <= linearTol ** 2 and np.dot(ang, ang) <= angularTol ** 2:
                break
        return True, True

    if max_steps > 0:
        interface.simulateToQuasistatic = short_simulation  # tapa el metodo de la clase
    try:
        yield
    finally:
        if max_steps > 0:
            del interface.simulateToQuasistatic
        for b, m in masses.items():
            p.changeDynamics(b, -1, mass=m)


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


def rotate_state(env, state, args):
    """El mismo estado con la caja girada 90 grados (antihorario, visto desde arriba).

    Gira el mapa de alturas y, en cada candidato, el indice de giro del objeto y la
    celda de su esquina. Esa celda puede quedar con decimales, porque el objeto no
    mide un multiplo exacto de resolutionA. La altura y la validez no cambian.
    """
    env = _base_env(env)
    n = args.selectedAction
    out = state.clone().reshape(-1)
    cand = out[:n * 5].reshape(n, 5).cpu().numpy().astype(np.float64)
    ok = cand[:, 4] > 0
    rot = cand[:, 0].astype(int)
    meshes = env.shapeDict[env.next_item_ID]
    size_y = np.array([m.extents[1] for m in meshes])[rot] / env.resolutionAct
    new = cand.copy()
    # Orden de IR-BPP: 0, 90, 180, 270 y despues 45, 135, 225, 315 grados.
    new[ok, 0] = (rot // 4 * 4 + (rot % 4 + 1) % 4)[ok]
    new[ok, 1] = (env.rangeY_A - cand[:, 2] - size_y)[ok]
    new[ok, 2] = cand[ok, 1]
    out[:n * 5] = torch.as_tensor(new.reshape(-1), dtype=out.dtype, device=out.device)
    side = env.space.heightmapC.shape[0]
    hm = out[-side * side:].reshape(side, side)
    out[-side * side:] = torch.rot90(hm, 1, (0, 1)).reshape(-1).clone()
    return out.reshape(state.shape)


def rotation_q_values(env, dqn, state, mask, args):
    """Q de cada candidato con la caja vista en 4 giros: tensor (4, A).

    La fila 0 es la vista original. Las 4 comparten la muestra de puntos del objeto
    (la red la sortea una vez por pasada), asi que solo cambia el giro.
    """
    states = [state]
    for _ in range(3):
        states.append(rotate_state(env, states[-1], args))
    with torch.no_grad():
        q = (dqn.online_net(torch.cat(states)) * dqn.support).sum(2)
        if mask is not None:
            q[:, (1 - mask[0]).bool()] = -math.inf
    return q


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


def added_void(env, valid):
    """Hueco tapado que agregaria cada candidato, como fraccion del contenedor.

    Solo geometria (sin simular): cuanto sube el mapa de alturas al poner el objeto,
    menos el volumen del objeto. NaN en los candidatos no validos.
    """
    env = _base_env(env)
    space, item = env.space, env.next_item_ID
    hm, step = space.heightmapC, space.stepSize
    cell = space.resolutionH ** 2
    item_volume = env.infoDict[item][0]["volume"]
    out = np.full(len(valid), np.nan)
    for i in np.flatnonzero(valid):
        rot, lx, ly = env.candidates[i][:3].astype(int)
        top, _, mask, _ = space.shotInfo[item][rot]
        x, y = lx * step, ly * step
        h = hm[x:x + top.shape[0], y:y + top.shape[1]]
        rise = np.maximum(space.posZmap[rot, lx, ly] + top - h, 0.0) * (mask > 0)
        out[i] = rise.sum() * cell - item_volume
    return out / float(np.prod(env.bin_dimension))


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


def _measure_trial(env, snap, action, target, reward, done, info, score, v):
    """Lo que paso en una prueba, para entrenar B2. Solo lee, no cambia nada."""
    env = _base_env(env)
    rot_idx, target_flb, height = target
    valid = bool(info.get("Valid", True)) if isinstance(info, dict) else True
    rec = {
        "action": int(action),
        "rot_idx": int(rot_idx),
        "target_x": float(target_flb[0]),
        "target_y": float(target_flb[1]),
        "target_z": float(height),
        "reward": float(reward),
        "done": bool(done),
        "valid": valid,
        # El objeto quedo dentro y el episodio sigue. NO es una etiqueta de
        # estabilidad (casi siempre es True): usar new_shift_* y others_max_move.
        "in_bin": bool(valid and not done),
        "value": float(v),
        "score": float(score),
    }
    # Cuanto se movieron los objetos que ya estaban (los empujo el nuevo?).
    # PyBullet trabaja con la escala de IR-BPP (x100): se pasa a metros.
    unit = float(env.interface.defaultScale[0])
    max_move, max_turn = 0.0, 0.0
    for body, (pos, orn, _, _) in snap["poses"].items():
        try:
            pos2, orn2 = p.getBasePositionAndOrientation(body)
        except Exception:  # noqa: BLE001
            continue
        max_move = max(max_move, float(np.linalg.norm(np.subtract(pos2, pos))) / unit)
        dot = min(1.0, abs(float(np.dot(orn, orn2))))
        max_turn = max(max_turn, 2.0 * math.acos(dot))
    rec["others_max_move"] = max_move  # metros
    rec["others_max_turn"] = max_turn  # radianes
    # Donde termino el objeto nuevo (si sigue en la caja).
    new_ids = [b for b in env.interface.objs if b not in set(snap["objs"])]
    rec["final_min"] = [math.nan] * 3
    rec["final_max"] = [math.nan] * 3
    rec["final_orn"] = [math.nan] * 4
    if new_ids:
        try:
            lo, hi = env.interface.get_wraped_AABB(new_ids[-1], inner=False)
            rec["final_min"] = [float(x) for x in lo]
            rec["final_max"] = [float(x) for x in hi]
            rec["final_orn"] = [float(x) for x in p.getBasePositionAndOrientation(new_ids[-1])[1]]
        except Exception:  # noqa: BLE001
            pass
    # Cuanto se alejo el objeto nuevo de donde se solto (esquina inferior, en metros).
    # Incluye el efecto de girar, porque se mide sobre la caja envolvente.
    fx, fy, fz = rec["final_min"]
    rec["new_shift_xy"] = float(math.hypot(fx - rec["target_x"], fy - rec["target_y"]))
    rec["new_drop_z"] = float(rec["target_z"] - fz)
    rec["heightmap_after"] = env.space.heightmapC.astype(np.float16).copy()
    return rec


def choose_action(env, dqn, state, mask, args, cfg, rng, stats=None, log=None, log_rng=None):
    """Devuelve el indice de candidato a ejecutar.

    cfg: dict con
      k            cuantos candidatos probar (1 = IR-BPP original)
      rank         "q" o "height"
      value        "none", "heightmap" o "q"
      beta         peso de la rugosidad en "heightmap"
      samples      objetos al azar para "q"
      force_trial  si True, simula aunque k=1 (prueba de sanidad de restore)
      trial_freeze     si True, en la prueba los objetos ya puestos no se mueven
      trial_max_steps  tope de pasos de fisica por prueba (0 = completa)
      void_weight  si > 0, a cada Q se le resta void_weight x 10 x hueco agregado
                   (10 = escala de la recompensa), sobre todos los candidatos y sin
                   simular; con k=1 se ejecuta directamente el mejor
      rot_avg      si True, Q = promedio de la red con la caja vista en 4 giros
                   (0, 90, 180 y 270 grados), sin simular
      log_random   pruebas extra con candidatos al azar fuera de los K, solo para
                   registrar (nunca se eligen); 0 = ninguna

    log: si es una lista, se le agrega un registro por decision con todas sus
         pruebas (datos para B2). Con log=None no se registra nada.
    """
    rot_avg = bool(cfg.get("rot_avg", False))
    if rot_avg:
        q_rot = rotation_q_values(env, dqn, state, mask, args)
        best_q_action = int(torch.argmax(q_rot[0]).item())
        if stats is not None:
            picks = torch.argmax(q_rot, dim=1)
            stats["rot_agree"] = stats.get("rot_agree", 0) + int((picks[1:] == picks[0]).sum().item())
        q = q_rot.mean(0)
    else:
        q = q_values(dqn, state, mask)
        best_q_action = int(torch.argmax(q).item())
    k = int(cfg.get("k", 1))

    void_weight = float(cfg.get("void_weight", 0.0))
    if void_weight > 0:
        valid = torch.isfinite(q).cpu().numpy()
        void = np.nan_to_num(added_void(env, valid))
        q = q - void_weight * 10.0 * torch.as_tensor(void, dtype=q.dtype, device=q.device)

    if k <= 1 and not cfg.get("force_trial", False):
        action = int(torch.argmax(q).item()) if void_weight > 0 or rot_avg else best_q_action
        if stats is not None:
            stats["changed"] = stats.get("changed", 0) + int(action != best_q_action)
        return action

    cands = top_k_candidates(q, env, k, cfg.get("rank", "q"))
    if not cands:
        return best_q_action

    extra = []
    n_random = int(cfg.get("log_random", 0)) if log is not None else 0
    if n_random > 0:
        valid_idx = [i for i in torch.nonzero(torch.isfinite(q)).flatten().tolist() if i not in set(cands)]
        if valid_idx:
            pick = (log_rng or np.random).choice(len(valid_idx), size=min(n_random, len(valid_idx)), replace=False)
            extra = [valid_idx[i] for i in pick]

    gamma = float(getattr(args, "discount", 0.99))
    best_action, best_score = cands[0], -math.inf
    t0 = time.perf_counter()
    base = _base_env(env)
    trials = []
    if log is not None:
        q_order = torch.argsort(q, descending=True).tolist()
        q_rank = {a: r for r, a in enumerate(q_order)}
        heightmap_before = base.space.heightmapC.astype(np.float16).copy()

    for action in cands + extra:
        is_extra = action not in cands
        if log is not None:
            rot_idx, target_flb, coord = base.action_to_position(action)
            target = (rot_idx, target_flb, base.space.posZmap[rot_idx, coord[0], coord[1]])
        snap = save_state(env)
        try:
            # Paso sobre el entorno base: los envoltorios de gym no deben contar las pruebas.
            with fast_trial(env, cfg.get("trial_freeze", False), int(cfg.get("trial_max_steps", 0))):
                _, reward, done, info = base.step(action)
            v = 0.0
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
            if log is not None:
                rec = _measure_trial(env, snap, action, target, reward, done, info, score, v)
                rec["q"] = float(q[action].item())
                rec["q_rank"] = int(q_rank[action])
                rec["cand_height"] = float(base.candidates[action][3])
                rec["random_extra"] = is_extra
                trials.append(rec)
        finally:
            restore_state(env, snap)
            free_state(snap)

        if not is_extra and score > best_score:
            best_action, best_score = action, score

    if log is not None:
        for rec in trials:
            rec["chosen"] = rec["action"] == best_action
        log.append({
            "item_id": int(base.next_item_ID),
            "step": int(base.item_idx),
            "best_q_action": best_q_action,
            "chosen_action": int(best_action),
            "heightmap_before": heightmap_before,
            "trials": trials,
        })

    if stats is not None:
        stats["trials"] = stats.get("trials", 0) + len(cands)
        stats["extra_trials"] = stats.get("extra_trials", 0) + len(extra)
        stats["search_time"] = stats.get("search_time", 0.0) + (time.perf_counter() - t0)
        stats["changed"] = stats.get("changed", 0) + int(best_action != best_q_action)
    return best_action
