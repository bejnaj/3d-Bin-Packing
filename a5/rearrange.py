"""Reacomodo dentro de la caja, versión «mudanza», con la física original de IR-BPP.

Solo cuando la caja se cerraría (ni la red ni el rescate tienen lugar para B, el objeto que llega):
  1. levantar un objeto A sin nada encima y simular cómo se asienta el resto sin él;
  2. con el mapa de alturas ya asentado, buscar lugares para A tras los cuales B quepa (encaje.c, sin física);
  3. soltar A en su lugar nuevo y simular; poner B como siempre (la red y, si no tiene lugar, el rescate).
Se acepta si nada sale de la caja y nada pasa de los 30 cm (o de lo que ya sobresalía antes). Si no, la caja
se restaura y se prueba otra opción, hasta `max_tries` simulaciones de A.
A conserva su cara de apoyo y solo gira en el eje vertical. No se mira ningún objeto posterior a B.

Todo es idéntico a IR-BPP + rescate hasta el primer reacomodo, así que la utilización nunca baja.
Es una acción extra del robot: se reporta aparte.
"""
import ctypes as C
import os
import subprocess
import time

import numpy as np
import pybullet as p
import transforms3d

from a5.lookahead import _base_env, free_state, q_values, restore_state, save_state
from a5.push import _inside
from a5.rescue import needs_rescue, try_rescue

N, RAYO = 32, 0.001
GIROS_B, GIROS_A, MUESTRA, GRUPOS = 32, 16, 300, 6
TOL = 0.001  # m
LEJOS = [-1000.0, -1000.0, 0.0]
_D = C.POINTER(C.c_double)
_lib = None


class Forma(C.Structure):
    _fields_ = [("nx", C.c_int), ("ny", C.c_int), ("alto", C.c_double), ("bot", C.c_double * (N * N)),
                ("top", C.c_double * (N * N)), ("m", C.c_ubyte * (N * N))]


def _dp(a):
    return a.ctypes.data_as(_D)


def _encaje():
    global _lib
    if _lib is None:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimentos", "reacomodo")
        so, src = os.path.join(d, "encaje.so"), os.path.join(d, "encaje.c")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            tmp = "%s.%d" % (so, os.getpid())
            subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", tmp, src, "-lm"])
            os.replace(tmp, so)
        _lib = C.CDLL(so)
        assert _lib.tam() == C.sizeof(Forma)
        _lib.lugares.argtypes = [_D, C.POINTER(Forma), C.c_int, C.c_double, _D, C.c_int]
        _lib.parejas.argtypes = [_D, C.POINTER(Forma), _D, C.c_int, C.POINTER(Forma), C.c_int, C.c_double, _D]
        _lib.raster.argtypes = [_D, C.POINTER(C.c_int), C.c_int, C.c_int, C.c_int, C.c_double, C.c_double, _D, _D]
    return _lib


def _raster(V, F, nx, ny, h):
    V, F = np.ascontiguousarray(V, float), np.ascontiguousarray(F, np.int32)
    b, t = np.empty(nx * ny), np.empty(nx * ny)
    _encaje().raster(_dp(V), F.ctypes.data_as(C.POINTER(C.c_int)), len(F), nx, ny, h, RAYO, _dp(b), _dp(t))
    return b, t


def _rotz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def formas(V, F, R, giros, h):
    """Siluetas de la pose R girada en el eje vertical (sin los giros que no caben en planta)."""
    fs, Ms = [], []
    for i in range(giros):
        M = _rotz(2 * np.pi * i / giros) @ R
        v = V @ M.T
        v = v - v.min(0)
        e = np.round(v.max(0), 6)
        nx, ny = np.ceil(np.round(e[:2] / h, 6)).astype(int)
        if nx > N or ny > N:
            continue
        b, t = _raster(v, F, nx, ny, h)
        m = t > -1e8
        if not m.any():
            b[:], t[:], m[:] = 0, e[2], True
        f = Forma(nx, ny, e[2])
        k = nx * ny
        f.bot[:k], f.top[:k], f.m[:k] = b.tolist(), t.tolist(), m.astype(int).tolist()
        fs.append(f)
        Ms.append(M)
    return (Forma * len(fs))(*fs), Ms


def _malla(base, body):
    m = base.interface.meshDict[body]
    return np.array(m.vertices) / base.interface.defaultScale, np.array(m.faces, np.int32)


def _rot(body):
    return np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(body)[1])).reshape(3, 3)


def _tapas(base):
    return {b: float(base.interface.get_wraped_AABB(b, inner=False)[1][2]) for b in base.interface.objs}


def libres(base):
    """Objetos de la caja sin nada encima."""
    h, bots, tops = base.resolutionH, {}, {}
    for b in base.packedId:
        V, F = _malla(base, b)
        pos = np.array(p.getBasePositionAndOrientation(b)[0]) / base.interface.defaultScale
        bots[b], tops[b] = _raster(V @ _rot(b).T + pos, F, N, N, h)
    out = []
    for b in base.packedId:
        m = bots[b] < 1e8
        otros = np.max([np.maximum(tops[o], 0) for o in base.packedId if o != b] or [np.zeros(N * N)], 0)
        if m.any() and not (otros[m] > bots[b][m] + 0.003).any():
            out.append(b)
    return out


def _simular(base, given=None):
    return base.interface.simulateToQuasistatic(givenId=given, linearTol=0.01, angularTol=0.01)[1]


def _levantar(base, A):
    """Saca A de la caja, asienta el resto y actualiza el mapa de alturas. False si algo se salió."""
    p.resetBasePositionAndOrientation(A, LEJOS, p.getBasePositionAndOrientation(A)[1])
    p.resetBaseVelocity(A, [0, 0, 0], [0, 0, 0])
    base.interface.objsDynamic.remove(A)
    ok = _simular(base) and _inside(base.interface)
    base.interface.objsDynamic.append(A)
    base.space.shot_whole()
    return ok


def _soltar(base, A, M, z, x, y):
    w = transforms3d.quaternions.mat2quat(M)
    flb = np.array([x * base.resolutionH, y * base.resolutionH, z]) * base.interface.defaultScale
    base.interface.reset_Wraped_Position_And_Orientation(A, flb, [w[1], w[2], w[3], w[0]])
    p.resetBaseVelocity(A, [0, 0, 0], [0, 0, 0])
    ok = _simular(base, A) and _inside(base.interface)
    base.space.shot_whole()
    return ok


def _opciones(base, A, fB, techo):
    """Lugares para A tras los cuales B cabe: [(suma final de alturas, M, z, x, y)]."""
    L = _encaje()
    H = np.ascontiguousarray(base.space.heightmapC, float).ravel().copy()
    una = np.empty((1, 4))
    if not L.lugares(_dp(H), fB, len(fB), techo, _dp(una), 1):
        return []  # ni sacando A cabe B
    V, F = _malla(base, A)
    fA, MA = formas(V, F, _rot(A), GIROS_A, base.resolutionH)
    if not len(fA):
        return []
    P = np.empty((len(fA) * N * N, 4))
    P = P[:L.lugares(_dp(H), fA, len(fA), techo, _dp(P), len(P))]
    P = P[np.argsort(P[:, 0], kind="stable")]
    if len(P) > MUESTRA:
        P = P[np.unique(np.linspace(0, len(P) - 1, MUESTRA).astype(int))]
    out, r = [], np.empty(8)
    for g in range(GRUPOS):  # el mejor de cada grupo, para tener opciones distintas
        Q = np.ascontiguousarray(P[g::GRUPOS])
        if len(Q) and L.parejas(_dp(H), fA, _dp(Q), len(Q), fB, len(fB), techo, _dp(r)):
            z, i, x, y = r[:4]
            j = np.array(H).reshape(N, N)
            for f, (zz, xx, yy) in ((fA[int(i)], (z, int(x), int(y))), (fB[int(r[5])], (r[4], int(r[6]), int(r[7])))):
                t = np.array(f.top[:f.nx * f.ny]).reshape(f.nx, f.ny)
                s = j[xx:xx + f.nx, yy:yy + f.ny]
                np.maximum(s, zz + t, out=s)
            out.append((float(j.sum()), MA[int(i)], float(z), int(x), int(y)))
    return out


def _poner_B(env, dqn, args, n_rot):
    """B entra como en IR-BPP (la red elige) o, si la red no tiene lugar, con el rescate."""
    base = _base_env(env)
    obs = base.cur_observation(genItem=False)
    if needs_rescue(env):
        out = try_rescue(env, n_rot, [])
        return out, "rescate"
    import torch
    from tools import get_mask_from_state
    st = torch.FloatTensor(obs).reshape((1, -1)).to(args.device)
    q = q_values(dqn, st, get_mask_from_state(st, args, args.bufferSize))
    return env.step(int(q.argmax().item())), "red"


def try_settle(env, dqn, args, n_rot, log):
    """Control: solo deja asentar la caja y reintenta B, con las mismas condiciones que try_rearrange."""
    base, t0 = _base_env(env), time.perf_counter()
    techo = float(base.bin_dimension[2])
    pr = {}
    rec = {"objeto": int(base.next_item_ID), "paso": int(base.item_idx), "util_antes": float(base.get_ratio()),
           "control": "solo asentar", "pruebas": [pr], "logrado": False}
    log.append(rec)
    antes, snap, res = _tapas(base), save_state(env), None
    if not (_simular(base) and _inside(base.interface)):
        pr["falla"] = "al asentar"
    else:
        base.space.shot_whole()
        out, pr["B"] = _poner_B(env, dqn, args, n_rot)
        if out is None:
            pr["falla"] = "B no cabe"
        elif out[2] or not out[3].get("Valid", True) or not _inside(base.interface):
            pr["falla"] = "algo se sale con B"
        elif max(t - max(techo, antes.get(b, 0.0)) for b, t in _tapas(base).items()) > TOL:
            pr["falla"] = "pasa los 30 cm"
        else:
            res = out
    if res is None:
        restore_state(env, snap)
    free_state(snap)
    rec.update(logrado=res is not None, util_despues=float(base.get_ratio()), seg=round(time.perf_counter() - t0, 1))
    if res is None:
        base.next_item_vec[0] = base.next_item_ID
    return res


def try_rearrange(env, dqn, args, n_rot, max_tries, log):
    """Intenta meter el objeto que llega moviendo uno. Devuelve lo mismo que step(), o None (caja intacta)."""
    base, t0 = _base_env(env), time.perf_counter()
    techo = float(base.bin_dimension[2])
    rec = {"objeto": int(base.next_item_ID), "paso": int(base.item_idx), "util_antes": float(base.get_ratio()),
           "libres": 0, "con_lugar": 0, "pruebas": [], "logrado": False}
    log.append(rec)
    antes, snap = _tapas(base), save_state(env)
    B = base.shapeDict[base.next_item_ID][0]
    fB, _ = formas(np.array(B.vertices), np.array(B.faces, np.int32), np.eye(3), GIROS_B, base.resolutionH)
    ops = []
    if len(fB):
        # Control: ¿B cabría solo por seguir asentando la caja, sin mover nada? Se anota; no cambia la decisión.
        _simular(base)
        base.space.shot_whole()
        H = np.ascontiguousarray(base.space.heightmapC, float).ravel().copy()
        rec["cabe_solo_asentando"] = bool(_encaje().lugares(_dp(H), fB, len(fB), techo, _dp(np.empty((1, 4))), 1))
        restore_state(env, snap)
        cand = libres(base)
        rec["libres"] = len(cand)
        for A in cand:
            if _levantar(base, A):
                o = _opciones(base, A, fB, techo)
                rec["con_lugar"] += bool(o)
                ops += [(v[0], A) + v[1:] for v in o]
            restore_state(env, snap)
    ops.sort(key=lambda v: v[0])
    res = None
    for _, A, M, z, x, y in ops[:max_tries]:
        pr = {"A": int(base.item_vec[base.packedId.index(A), 0]), "z": z, "x": x, "y": y}
        rec["pruebas"].append(pr)
        # Se repite el levantamiento: la caja sin A queda como cuando se buscaron los lugares.
        if not _levantar(base, A):
            pr["falla"] = "al levantar"
        elif not _soltar(base, A, M, z, x, y):
            pr["falla"] = "A o el resto se sale"
        else:
            out, pr["B"] = _poner_B(env, dqn, args, n_rot)
            if out is None:
                pr["falla"] = "B no cabe tras asentarse A"
            elif out[2] or not out[3].get("Valid", True) or not _inside(base.interface):
                pr["falla"] = "algo se sale con B"
            else:
                ahora = _tapas(base)
                pasa = max(t - max(techo, antes.get(b, 0.0)) for b, t in ahora.items())
                pr["sobresale"] = max(0.0, max(ahora.values()) - techo)
                if pasa > TOL:
                    pr["falla"] = "pasa los 30 cm"
                else:
                    res = out
        if res is not None:
            break
        restore_state(env, snap)
    free_state(snap)
    rec.update(logrado=res is not None, util_despues=float(base.get_ratio()), seg=round(time.perf_counter() - t0, 1))
    if res is None:
        base.next_item_vec[0] = base.next_item_ID
    return res


def cargar_cierre(env, corrida, seq):
    """Rearma una caja cerrada guardada con --log-cierre (llamar justo después de env.reset(index=seq))."""
    import glob
    import pickle
    base = _base_env(env)
    ruta, = glob.glob(os.path.join(corrida, "t*", "cierre_%04d.pkl" % seq))
    with open(ruta, "rb") as f:
        d = pickle.load(f)
    if "poses" not in d:
        raise SystemExit("La caja %d no se cerró por falta de lugar." % seq)
    for i, (item, pos, q) in enumerate(zip(d["objetos"], d["poses"], d["quats"])):
        base.id = base.interface.addObject(base.dicPath[item][0:-4], targetFLB=pos, rotation=[float(v) for v in q],
                                           linearDamping=0.5, angularDamping=0.5)
        base.packed.append([item, base.dicPath[item], np.array(pos), np.array(q)])
        base.packedId.append(base.id)
        base.item_vec[i, 0], base.item_vec[i, -1] = item, 1
        base.item_idx += 1
    for _ in range(len(d["ids"]) - 1):
        base.item_creator.preview(1)
        base.item_creator.update_item_queue(0)
    base.space.shot_whole()
    obs = base.cur_observation()
    assert int(base.next_item_ID) == d["ids"][-1] and abs(base.get_ratio() - d["util"]) < 1e-6
    base.error_cierre = float(np.abs(base.space.heightmapC - d["mapas"][-1]).max())
    return obs
