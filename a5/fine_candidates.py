"""La red elige tambien entre lugares de la grilla de 1 cm (IR-BPP solo ve cada 2 cm).

Los candidatos nuevos se generan igual que en IR-BPP (vertices convexos de las zonas de
igual altura), con los mismos 8 giros. Los originales conservan exactamente su nota: los
nuevos se califican con el mismo contexto (valor y promedio de los 500 originales), y la
posicion se entrega en celdas de 2 cm con medio punto (p. ej. 3,5 = 7 cm).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from a5.lookahead import _base_env
from a5.refine import IRBPP_ROT, N_ROT
from a5.rescue import rescue_step


def fine_candidates(env):
    """Candidatos de la grilla de 1 cm que no estan en la de 2 cm: filas (giro, x, y, altura) en cm."""
    from environment.physics0.cvTools import getConvexHullActions
    base = _base_env(env)
    hm, item, res = base.space.heightmapC, base.next_item_ID, base.resolutionH
    pos = np.full((base.rotNum,) + hm.shape, 1e3)
    for r in range(base.rotNum):
        _, bottom, _, mask = base.space.shotInfo[item][r]
        size = np.round(base.shapeDict[item][r].extents, decimals=6)
        nx, ny = bottom.shape
        for x in range(hm.shape[0] - nx + 1):
            for y in range(hm.shape[1] - ny + 1):
                z = np.max((hm[x:x + nx, y:y + ny] - bottom) * mask)
                if np.round(z + size[2] - base.bin_dimension[2], decimals=6) <= 0:
                    pos[r, x, y] = z
    cand = getConvexHullActions(pos, (pos < 1e3).astype(float), base.heightResolution)
    if cand is None:
        return np.zeros((0, 4))
    step = base.space.stepSize
    return cand[(cand[:, 1] % step != 0) | (cand[:, 2] % step != 0)][:, :4]


def joint_q(dqn, state, mask, extra, args, step=2):
    """Q de los 500 originales (identico a IR-BPP) y de los `extra`, en la misma escala."""
    from model import observation_decode_irregular
    net = dqn.online_net
    with torch.no_grad():
        item, valid, hm, cand = observation_decode_irregular(state, args)
        n = cand.size(1)
        more = torch.as_tensor(extra, dtype=cand.dtype, device=cand.device).clone()
        more[:, 1:3] /= step
        inputs = torch.cat((cand[0], more))
        idx = np.random.randint(net.shapeArray.shape[1], size=args.samplePointsNum)
        shape = net.shapeArray[item[:, 0].long().cpu()][:, idx].to(args.device)
        shape_f = torch.max(net.shapeEncoder(shape), dim=1)[0]
        map_f = net.heightEncoder(hm.reshape(1, 1, net.MapLength, net.MapLength)).reshape(1, -1)
        emb = net.project_layer(torch.cat((shape_f.expand(len(inputs), -1), map_f.expand(len(inputs), -1),
                                           net.init_candidate_embed(inputs)), dim=1))
        emb[:n][valid[0] == 0] = 0
        v = net.fc_z_v(F.relu(net.fc_h_v(emb[:n].mean(0, keepdim=True))))
        a = net.fc_z_a(F.relu(net.fc_h_a(emb)))
        q = (F.softmax(v + a - a[:n].mean(0, keepdim=True), dim=1) * dqn.support).sum(1)
        q[:n][(1 - mask[0]).bool()] = -math.inf
    return q[:n], q[n:]


def fine_step(env, dqn, state, mask, args, stats, log=None):
    """step() con el mejor lugar segun la red entre los de 2 cm y los de 1 cm."""
    base = _base_env(env)
    extra = fine_candidates(env)
    q0, q1 = joint_q(dqn, state, mask, extra, args, base.space.stepSize)
    a0 = int(torch.argmax(q0).item())
    best1 = float(q1.max()) if len(q1) else -math.inf
    use = best1 > float(q0[a0])
    if log is not None:
        log.append({"paso": int(base.item_idx), "originales": int(mask.sum()), "nuevos": len(extra),
                    "q_original": float(q0[a0]), "q_nuevo": best1 if len(q1) else None, "cambia": bool(use)})
    if not use:
        return env.step(a0)
    stats["changed"] = stats.get("changed", 0) + 1
    r, x, y, z = extra[int(torch.argmax(q1).item())]
    return rescue_step(env, (float(z), IRBPP_ROT[int(r)], int(x), int(y)), N_ROT)
