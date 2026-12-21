"""Empujar tras colocar (idea #4 de la lista del 19-12).

IR-BPP suelta el objeto y simula hasta que se queda quieto. Aqui, despues de eso, se prueba
darle un empujon horizontal en cada direccion de `DIRS` y cada velocidad inicial de `speeds`
(unidades del mundo de PyBullet, que esta escalado x100: 1 = 1 cm/s; sin giro) y se simula de
nuevo toda la caja. Si no se empuja, la caja queda exactamente como la dejo IR-BPP.

Se descarta un empujon si saca un objeto de la caja o si inclina algun objeto mas de `max_tilt`
grados respecto de simular lo mismo sin empujar (v2, 21-12: la v1 premiaba volcar objetos, porque
asi baja el mapa de alturas; dio -13 puntos en 4 cajas).

Criterios (`crit`):
  hm  v1: el empujon que mas baja la suma del mapa de alturas (Heightmap-Minimization).
  q   v2: el empujon que deja la mejor nota Q de la red para el objeto siguiente (ya visible
      cuando se decide el empujon, como en IR-BPP). Si el objeto siguiente no cabe en ningun
      lado con un empujon pero si sin el, ese empujon pierde.
Se empuja solo si la mejora frente a no empujar es al menos `min_gain`.

Es una accion extra del robot (cambia las reglas respecto de IR-BPP): se reporta aparte.
"""
import math

import numpy as np
import pybullet as p

from a5.lookahead import _base_env, free_state, q_values, restore_state, save_state

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def _inside(interface):
    for body in interface.objsDynamic:
        minC, maxC = interface.get_wraped_AABB(body)
        mid = (maxC - minC) / 2 + minC
        if mid[0] <= 0 or mid[0] >= interface.bin[0] or mid[1] <= 0 or mid[1] >= interface.bin[1] or mid[2] <= 0:
            return False
    return True


def _flb_cm(base, body):
    return np.array(base.interface.get_Wraped_Position_And_Orientation(body, inner=False)[0]) * 100


def _ups(interface):
    """Eje z propio de cada objeto, en el mundo."""
    out = {}
    for body in interface.objsDynamic:
        m = np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(body)[1])).reshape(3, 3)
        out[body] = m[:, 2]
    return out


def _max_tilt(ref, now):
    t = 0.0
    for body, u in ref.items():
        if body in now:
            t = max(t, math.degrees(math.acos(float(np.clip(np.dot(u, now[body]), -1.0, 1.0)))))
    return t


def _value(base, crit, dqn, args):
    """Puntaje (mayor = mejor) del estado actual de la caja, o None si algo salio de la caja."""
    if not _inside(base.interface):
        return None
    base.space.shot_whole()
    if crit == "hm":
        return -float(base.space.heightmapC.sum())
    import torch
    from tools import get_mask_from_state
    obs = base.cur_observation(genItem=False)
    st = torch.FloatTensor(obs).reshape((1, -1)).to(args.device)
    q = q_values(dqn, st, get_mask_from_state(st, args, args.bufferSize))
    fin = torch.isfinite(q)
    return float(q[fin].max().item()) if fin.any() else -1e9


def _push(base, body, d, speed):
    p.resetBaseVelocity(body, [d[0] * speed, d[1] * speed, 0.0], [0.0, 0.0, 0.0])
    base.interface.simulateToQuasistatic(givenId=None, linearTol=0.01, angularTol=0.01)


def push_after(env, state, speeds, min_gain, log, crit="hm", dqn=None, args=None, max_tilt=None):
    """Llamar justo despues de un env.step() valido que no cerro la caja. Devuelve el estado nuevo."""
    base = _base_env(env)
    body = base.id
    if not base.packedId or base.packedId[-1] != body:
        return state  # el objeto no quedo (step invalido)
    snap = save_state(env)
    # Referencia: simular lo mismo sin empujar (los objetos siguen asentandose solos).
    _push(base, body, (0, 0), 0.0)
    v0 = _value(base, crit, dqn, args)
    ups0 = _ups(base.interface)
    restore_state(env, snap)
    if v0 is None:
        free_state(snap)
        log.append({"v0": None, "elegido": None})
        return state
    pos0 = _flb_cm(base, body)
    tries = [(d, v) for v in speeds for d in DIRS]
    scores = []
    for d, v in tries:
        restore_state(env, snap)
        _push(base, body, d, v)
        tilt = _max_tilt(ups0, _ups(base.interface))
        s = _value(base, crit, dqn, args)
        if s is not None and max_tilt is not None and tilt > max_tilt:
            s = None
        fin = _flb_cm(base, body)
        scores.append((s, float(np.linalg.norm(fin - pos0)), round(tilt, 2), [round(float(v), 2) for v in fin]))
    restore_state(env, snap)
    ok = [(t[0] - v0, i) for i, t in enumerate(scores) if t[0] is not None]
    best = max(ok) if ok else None
    entry = {"crit": crit, "v0": v0, "pruebas": scores, "elegido": None, "inicio": [round(float(v), 2) for v in pos0],
             "tries": [[list(d), v] for d, v in tries]}
    if best is not None and best[0] >= min_gain:
        i = best[1]
        _push(base, body, *tries[i])
        tilt = _max_tilt(ups0, _ups(base.interface))
        s = _value(base, crit, dqn, args)
        if s is None or (max_tilt is not None and tilt > max_tilt):  # la repeticion no salio igual
            restore_state(env, snap)
        else:
            entry["elegido"] = i
            entry["v_final"] = s
    free_state(snap)
    log.append(entry)
    base.space.shot_whole()
    return base.cur_observation(genItem=False)
