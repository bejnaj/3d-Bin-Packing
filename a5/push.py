"""Empujar tras colocar (idea #4 de la lista del 19-12).

IR-BPP suelta el objeto y simula hasta que se queda quieto. Aqui, despues de eso, se prueba
darle un empujon horizontal en cada direccion de `DIRS` y cada velocidad inicial de `speeds`
(unidades del mundo de PyBullet, que esta escalado x100: 1 = 1 cm/s; sin giro),
se simula de nuevo toda la caja y se mide el mapa de alturas visto desde arriba. Se queda el
empujon que mas baja la suma del mapa (criterio de Heightmap-Minimization), o ninguno si
ninguno la baja al menos `min_gain` frente a simular lo mismo sin empujar. Si no se empuja, la caja
queda exactamente como la dejo IR-BPP. Un empujon que saca cualquier objeto de la caja se descarta.

Es una accion extra del robot (cambia las reglas respecto de IR-BPP): se reporta aparte.
"""
import numpy as np
import pybullet as p

from a5.lookahead import _base_env, free_state, restore_state, save_state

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


def _push(base, body, d, speed):
    p.resetBaseVelocity(body, [d[0] * speed, d[1] * speed, 0.0], [0.0, 0.0, 0.0])
    base.interface.simulateToQuasistatic(givenId=None, linearTol=0.01, angularTol=0.01)
    if not _inside(base.interface):
        return None
    base.space.shot_whole()
    return float(base.space.heightmapC.sum())


def push_after(env, state, speeds, min_gain, log):
    """Llamar justo despues de un env.step() valido que no cerro la caja. Devuelve el estado nuevo."""
    base = _base_env(env)
    body = base.id
    if not base.packedId or base.packedId[-1] != body:
        return state  # el objeto no quedo (step invalido)
    snap = save_state(env)
    # Referencia: simular lo mismo sin empujar (los objetos siguen asentandose solos).
    h0 = _push(base, body, (0, 0), 0.0)
    restore_state(env, snap)
    if h0 is None:
        free_state(snap)
        log.append({"h0": None, "elegido": None})
        return state
    pos0 = _flb_cm(base, body)
    tries = [(d, v) for v in speeds for d in DIRS]
    scores = []
    for d, v in tries:
        restore_state(env, snap)
        s = _push(base, body, d, v)
        scores.append((s, float(np.linalg.norm(_flb_cm(base, body) - pos0))))
    restore_state(env, snap)
    ok = [(h0 - s, i) for i, (s, _) in enumerate(scores) if s is not None]
    best = max(ok) if ok else None
    entry = {"h0": h0, "pruebas": scores, "elegido": None}
    if best is not None and best[0] >= min_gain:
        i = best[1]
        s = _push(base, body, *tries[i])
        if s is None:  # la repeticion no salio igual y saco algo: volver a no empujar
            restore_state(env, snap)
        else:
            entry["elegido"] = i
            entry["h_final"] = s
    free_state(snap)
    log.append(entry)
    base.space.shot_whole()
    return base.cur_observation(genItem=False)
