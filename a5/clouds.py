"""Corregir la nube de puntos que ve la red: en 50 de los 180 objetos de Kitchen no calza con la malla que se simula.

La mayoria solo trae otro tamano (hasta ~23 % mas grande); unas pocas ademas vienen giradas en torno a la vertical.
Se busca la escala pareja y el giro vertical que mejor calzan; las nubes que ya calzan no se tocan.
"""
import numpy as np
from scipy.spatial import cKDTree

TOL = 0.004  # m


def misfit(cloud, mesh):
    return float(np.abs(np.ptp(cloud, axis=0) - mesh.extents).max())


def fit(cloud, mesh, n=3000):
    """(nube corregida, grados, escala, distancia media a la malla antes y despues, en m)."""
    rng = np.random.RandomState(0)  # no toca el generador global: los sorteos de la red quedan iguales
    cum = np.cumsum(mesh.area_faces)
    tri = mesh.triangles[np.searchsorted(cum, rng.rand(8 * n) * cum[-1])]
    u = rng.rand(8 * n, 2)
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    surf = tri[:, 0] + u[:, :1] * (tri[:, 1] - tri[:, 0]) + u[:, 1:] * (tri[:, 2] - tri[:, 0])
    tree = cKDTree(surf - mesh.bounds[0])
    pts = cloud[rng.choice(len(cloud), n, replace=False)]

    def move(c, deg, s, ref):
        a = np.radians(deg)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        return (c.dot(rot.T) - ref.dot(rot.T).min(0)) * s

    s = mesh.extents[2] / np.ptp(cloud[:, 2])
    err = {d: tree.query(move(pts, d, s, cloud))[0].mean() for d in range(0, 360, 5)}
    best = min(err, key=err.get)
    if err[best] > 0.8 * err[0]:  # tazones redondos: no girar por una diferencia minima
        best = 0
    return move(cloud, best, s, cloud), best, s, float(tree.query(pts - cloud.min(0))[0].mean()), float(err[best])


def fix_clouds(args, verbose=False):
    """Corrige args.shapeArray (antes de crear la red). Devuelve [(id, grados, escala, dist antes, dist despues, desajuste)]."""
    out, clouds = [], np.array(args.shapeArray)
    for k in range(len(clouds)):
        mesh = args.shapeDict[k][0]
        if misfit(clouds[k], mesh) < TOL:
            continue
        c, deg, s, a, b = fit(clouds[k], mesh)
        clouds[k] = c
        out.append((k, deg, s, a, b, misfit(c, mesh)))
        if verbose:
            print("%3d giro %3d escala %.3f distancia a la malla %.1f -> %.1f mm, medidas difieren %.1f mm" % (k, deg, s, 1e3 * a, 1e3 * b, 1e3 * out[-1][5]))
    args.shapeArray = clouds
    return out
