"""Elegir la cara de apoyo: ademas de la pose que trae la secuencia, ofrecer las poses estables del objeto.

Cada pose nueva se agrega como un "objeto" mas (id >= 180) con su malla, silueta y nube de puntos giradas; los
originales no se tocan. Cambia las reglas de IR-BPP (alli la cara viene fija): declararlo al comparar.
Estable: probabilidad >= pmin segun trimesh (cae en esa cara al soltarlo al azar). La pose dada siempre esta.
"""
import math, os, pickle

import numpy as np
import torch

from a5.lookahead import _base_env, q_values


def rotate_obj(src, dst, rot):
    """Gira los vertices del .obj sin juntar sus partes convexas (trimesh las uniria y PyBullet las rellenaria)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = "%s.%d" % (dst, os.getpid())
    with open(src) as f, open(tmp, "w") as g:
        for line in f:
            if line.startswith("v "):
                line = "v %.8f %.8f %.8f\n" % tuple(rot.dot(np.array(line.split()[1:4], dtype=float)))
            g.write(line)
    os.replace(tmp, dst)


def build(args, pmin):
    """Calcula (una vez, queda en disco) las poses nuevas: [(id original, rotacion, nombre, siluetas)]."""
    import trimesh
    from tools import gen_ray_origin_direction, load_mesh_plain, shot_item
    path = "./dataset/%s/caras_%g.pkl" % (args.dataset, pmin)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    side = np.ceil(args.bin_dimension[:2] / args.resolutionH).astype(int)
    ro, rd = gen_ray_origin_direction(side[0], side[1], args.resolutionH, False)
    out = []
    for k, name in torch.load(args.dicPath).items():
        m = trimesh.load(os.path.join(args.objPath, name))
        T, prob = trimesh.poses.compute_stable_poses(m.convex_hull, center_mass=m.center_mass, threshold=pmin)
        for i, t in enumerate(T):
            if t[2, 2] > 0.999:  # la cara dada
                continue
            new = "caras_%g/%d_%d.obj" % (pmin, k, i)
            rotate_obj(os.path.join(args.objPath, name), os.path.join(args.objPath, new), t[:3, :3])
            shots = []
            for r in load_mesh_plain(os.path.join(args.objPath, new), args.ZRotNum, "BoundingBox", 1):
                nx, ny = np.ceil(np.round(r.extents, 6)[:2] / args.resolutionH).astype(np.int32)
                # Mas ancho que la caja: get_possible_position nunca lo usa.
                shots.append((None,) * 4 if nx > side[0] or ny > side[1] else shot_item(r, ro, rd, nx, ny))
            out.append((k, t[:3, :3], new, shots))
    with open(path + ".%d" % os.getpid(), "wb") as f:
        pickle.dump(out, f)
    os.replace(path + ".%d" % os.getpid(), path)
    return out


def add_faces(args, pmin):
    """Agrega las poses a args (antes de crear el entorno y la red). Devuelve {id original: [ids de sus poses]}."""
    from tools import load_mesh_plain
    names = torch.load(args.dicPath)
    faces = {k: [k] for k in names}
    rng = np.random.get_state()  # trimesh usa el generador global: no alterar los sorteos de la red
    poses = build(args, pmin)
    np.random.set_state(rng)
    old = torch.as_tensor(args.shapeArray, dtype=torch.float32)
    clouds = torch.empty((len(old) + len(poses),) + tuple(old.shape[1:]))
    clouds[:len(old)] = old
    for j, (k, rot, name, shots) in enumerate(poses, len(old)):
        names[j] = name
        faces[k].append(j)
        args.shapeDict[j] = load_mesh_plain(os.path.join(args.objPath, name), args.ZRotNum, "BoundingBox", args.meshScale)
        # Mismo volumen que el original: girar no debe cambiar la utilizacion ni por redondeo.
        args.infoDict[j] = [{"volume": args.infoDict[k][0]["volume"], "extents": m.extents} for m in args.shapeDict[j]]
        args.shotInfo[j] = shots
        c = old[k] @ torch.as_tensor(rot.T, dtype=torch.float32)
        clouds[j] = c - c.min(0)[0]  # IR-BPP entrega las nubes con la esquina en el origen
    args.shapeArray = clouds
    args.dicPath = "./dataset/%s/id2shape_caras_%g.pt" % (args.dataset, pmin)
    torch.save(names, args.dicPath + ".%d" % os.getpid())
    os.replace(args.dicPath + ".%d" % os.getpid(), args.dicPath)
    return faces


def choose_face(env, dqn, state, args, faces, mode, stats, log):
    """Deja en el entorno la pose elegida y devuelve la accion; None si no cabe en ninguna (queda la dada).

    mode "q": la pose y el lugar con mayor Q. mode "low": en cada pose, el lugar que elige la red; gana la pose
    cuyo tope queda mas bajo (regla simple, para saber si la red aporta al elegir la cara).
    """
    from tools import get_mask_from_state
    b = _base_env(env)
    given, best, rng = b.next_item_ID, None, None
    rows = []
    for j in faces[given]:
        if j != given:
            b.next_item_ID = j
            state = torch.FloatTensor(b.cur_observation(genItem=False)).reshape((1, -1)).to(args.device)
        mask = get_mask_from_state(state, args, args.bufferSize)
        if b.space.naiveMask.sum() == 0:
            continue
        q = q_values(dqn, state, mask)
        if j == given:
            rng = np.random.get_state()  # la red sortea puntos: mirar otras poses no altera los sorteos siguientes
        a = int(q.argmax())
        rot, z = int(b.candidates[a][0]), float(b.candidates[a][3])
        top = z + float(b.shapeDict[j][rot].extents[2])
        score = float(q[a]) if mode == "q" else -top
        rows.append((int(j), float(q[a]), top))
        if best is None or score > best[0]:
            best = (score, j, a)
    if rng is not None:
        np.random.set_state(rng)
    chosen = given if best is None else best[1]
    if b.next_item_ID != chosen or len(faces[given]) > 1:
        b.next_item_ID = chosen
        b.cur_observation(genItem=False)  # candidatos y alturas de la pose elegida
    log.append({"objeto": int(given), "elegida": int(chosen), "poses": rows})
    stats["changed"] = stats.get("changed", 0) + int(chosen != given)
    assert best is None or math.isfinite(best[0])
    return None if best is None else best[2]
