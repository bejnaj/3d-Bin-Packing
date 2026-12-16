"""Rescate del final de la caja.

IR-BPP cierra la caja cuando su grilla (2 cm, 8 giros) no tiene ningun lugar para el
objeto que llega. Aqui, solo en ese momento, se busca con una grilla de 1 cm y mas giros,
con el mismo criterio de "cabe" (altura de apoyo + alto del objeto <= alto de la caja).
Hasta el primer rescate todo es identico a IR-BPP, asi que la utilizacion nunca baja.
"""
import numpy as np
import transforms3d

from a5.lookahead import _base_env

_shots = {}


def needs_rescue(env):
    return _base_env(env).space.naiveMask.sum() == 0


def _item_shot(base, item, i, n_rot):
    """Siluetas del objeto girado i/n_rot de vuelta: (extents, abajo, mascara, cuaternion xyzw)."""
    key = (item, i, n_rot)
    if key not in _shots:
        from tools import extendMat, shot_item
        rot = transforms3d.euler.euler2mat(0, 0, 2 * np.pi * i / n_rot, "sxyz")
        mesh = base.shapeDict[item][0].copy()
        mesh.apply_transform(extendMat(rot))
        size = np.round(mesh.extents, decimals=6)
        nx, ny = np.ceil(np.round(size[:2] / base.resolutionH, 6)).astype(int)
        side_x, side_y = base.space.heightmapC.shape
        if nx > side_x or ny > side_y:
            _shots[key] = None
        else:
            _, bottom, _, mask = shot_item(mesh, base.space.ray_origins, base.space.ray_directions, nx, ny)
            w, x, y, z = transforms3d.quaternions.mat2quat(rot)
            _shots[key] = (size, bottom, mask, np.array([x, y, z, w]))
    return _shots[key]


def fine_positions(env, n_rot=32, info=None):
    """Lugares validos en la grilla de 1 cm: lista de (altura, giro, x, y) en celdas.

    info["exceso"]: cuanto se pasa del borde (m) el mejor lugar (<= 0 si cabe).
    """
    best = np.inf
    base = _base_env(env)
    hm, item = base.space.heightmapC, base.next_item_ID
    found = []
    for i in range(n_rot):
        shot = _item_shot(base, item, i, n_rot)
        if shot is None:
            continue
        size, bottom, mask, _ = shot
        nx, ny = bottom.shape
        for x in range(hm.shape[0] - nx + 1):
            for y in range(hm.shape[1] - ny + 1):
                z = np.max((hm[x:x + nx, y:y + ny] - bottom) * mask)
                best = min(best, z + size[2] - base.bin_dimension[2])
                if np.round(z + size[2] - base.bin_dimension[2], decimals=6) <= 0:
                    found.append((float(z), i, x, y))
    if info is not None:
        info["exceso"] = float(best)
    return found


def rescue_step(env, pos, n_rot=32):
    """Suelta el objeto en `pos` con el step() de IR-BPP. Devuelve lo mismo que step()."""
    base = _base_env(env)
    z, i, x, y = pos
    quat = _item_shot(base, base.next_item_ID, i, n_rot)[3]
    flb = np.round((x * base.resolutionH, y * base.resolutionH, base.bin_dimension[2]), decimals=6)
    old = base.transformation
    base.transformation = quat.reshape(1, 4)
    base.space.posZmap[0, 0, 0] = z
    base.action_to_position = lambda action: (0, flb, (0, 0))
    base.prejudge = lambda *a: True  # ya se comprobo que cabe
    try:
        return base.step(0)
    finally:
        base.transformation = old
        del base.action_to_position, base.prejudge


def try_rescue(env, n_rot, log):
    """Intenta salvar la caja. None = no hay lugar (se cierra como en IR-BPP)."""
    base = _base_env(env)
    info = {}
    found = fine_positions(env, n_rot, info)
    n = n_rot // 8
    rec = {
        "objeto": int(base.next_item_ID), "paso": int(base.item_idx), "util_antes": float(base.get_ratio()),
        "alto_objeto": float(base.shapeDict[base.next_item_ID][0].extents[2]),
        "alto_medio_caja": float(base.space.heightmapC.mean()),
        "exceso": info["exceso"],
        "lugares": len(found),
        "lugares_8_giros": sum(f[1] % n == 0 for f in found),
        "lugares_2cm": sum(f[2] % 2 == 0 and f[3] % 2 == 0 for f in found),
        "lugares_2cm_8_giros": sum(f[1] % n == 0 and f[2] % 2 == 0 and f[3] % 2 == 0 for f in found),
    }
    log.append(rec)
    if not found:
        return None
    out = rescue_step(env, min(found), n_rot)
    rec["adentro"] = bool(out[3].get("Valid", True) and not out[2])
    rec["util_despues"] = float(base.get_ratio())
    if rec["adentro"]:
        # Cuanto sobresale del borde superior el objeto ya asentado (m).
        hi = base.interface.get_wraped_AABB(base.interface.objs[-1], inner=False)[1]
        rec["sobresale"] = float(max(0.0, hi[2] - base.bin_dimension[2]))
    return out
