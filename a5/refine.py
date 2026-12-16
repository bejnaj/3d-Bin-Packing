"""Ajuste fino: la red elige el lugar y aqui solo se afina, buscando apoyar mas abajo.

Alrededor del candidato elegido se prueban corrimientos de 1 cm y giros de 11,25 grados
(hasta +-22,5), con el centro del objeto casi fijo. Solo geometria, sin simular. Si ningun
vecino baja al menos `min_drop`, se usa el lugar original.
"""
import numpy as np

from a5.lookahead import _base_env, free_state, restore_state, save_state
from a5.rescue import _item_shot, rescue_step

N_ROT = 32
# Giros de IR-BPP (0, 90, 180, 270, 45, 135, 225, 315 grados) en pasos de 1/32 de vuelta.
IRBPP_ROT = [0, 8, 16, 24, 4, 12, 20, 28]


def find_lower(env, action, min_drop=0.001, shift=1, turns=2):
    """(posicion (z, giro, x, y), altura original). posicion None = dejar la original."""
    base = _base_env(env)
    hm, item, step = base.space.heightmapC, base.next_item_ID, base.space.stepSize
    r, lx, ly = base.candidates[action][:3].astype(int)
    z0 = float(base.space.posZmap[r, lx, ly])
    i0, x0, y0 = IRBPP_ROT[r], lx * step, ly * step
    size0 = _item_shot(base, item, i0, N_ROT)[0] / base.resolutionH
    cx, cy = x0 + size0[0] / 2, y0 + size0[1] / 2
    best, best_key = None, None
    for di in range(-turns, turns + 1):
        i = (i0 + di) % N_ROT
        shot = _item_shot(base, item, i, N_ROT)
        if shot is None:
            continue
        size, bottom, mask, _ = shot
        nx, ny = bottom.shape
        mx = int(round(cx - size[0] / base.resolutionH / 2)) if di else x0
        my = int(round(cy - size[1] / base.resolutionH / 2)) if di else y0
        for x in range(max(0, mx - shift), min(hm.shape[0] - nx, mx + shift) + 1):
            for y in range(max(0, my - shift), min(hm.shape[1] - ny, my + shift) + 1):
                z = float(np.max((hm[x:x + nx, y:y + ny] - bottom) * mask))
                if z > z0 - min_drop or np.round(z + size[2] - base.bin_dimension[2], 6) > 0:
                    continue
                # El mas bajo (a 0,1 mm) y, si empatan, el que menos se aleja del original.
                key = (round(z, 4), abs(di), abs(x - mx) + abs(y - my))
                if best_key is None or key < best_key:
                    best, best_key = (z, i, x, y), key
    return best, z0


def _result(env, out):
    base = _base_env(env)
    ok = bool(out[3].get("Valid", True) and not out[2])
    if not ok:
        return {"adentro": False}
    lo, hi = base.interface.get_wraped_AABB(base.interface.objs[-1], inner=False)
    return {"adentro": True, "base": float(lo[2]), "tope": float(hi[2]),
            "altura_media": float(base.space.heightmapC.mean())}


def refine_step(env, action, stats, log=None):
    """step() con ajuste fino. Con log (lista) tambien simula el lugar original, para comparar."""
    base = _base_env(env)
    pos, z0 = find_lower(env, action)
    rec = {"paso": int(base.item_idx), "objeto": int(base.next_item_ID), "z0": z0, "z": pos[0] if pos else z0}
    if log is not None:
        log.append(rec)
    if pos is None:
        return env.step(action)
    stats["changed"] = stats.get("changed", 0) + 1
    if log is not None:
        snap = save_state(env)
        try:
            rec["original"] = _result(env, base.step(action))
        finally:
            restore_state(env, snap)
            free_state(snap)
    out = rescue_step(env, pos, N_ROT)
    if log is not None:
        rec["afinado"] = _result(env, out)
    return out
