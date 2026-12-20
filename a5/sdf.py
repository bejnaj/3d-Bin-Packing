"""Campo de distancias truncado (TSDF) del contenedor, al estilo SDF-Pack (Pan et al., IROS 2023,
arXiv 2307.07356). Implementacion propia a partir de la formula del paper; el repositorio de los
autores no tiene licencia, asi que no se copio codigo.

Contenedor: mapa de alturas de IR-BPP (celdas de 1 cm); en z, voxeles de 2 mm. Todo lo que esta bajo
la superficie cuenta como ocupado; paredes y piso tambien. Distancia de Chebyshev en cm (z escalado)
hasta lo ocupado, truncada a 5 cm, como en el codigo de los autores.

Puntaje SDF-Pack de una colocacion (menor = mejor):
    k + 2,5 * (TSDF medio en los voxeles del objeto) + 10 * (1 - cbrt(V / caja envolvente))
k = altura de apoyo en voxeles de 2 mm; V y la caja envolvente en voxeles.

Formas de elegir (VARIANTES):
  sdfpack     SDF-Pack puro: rejilla de 1 cm, los 8 giros de IR-BPP.
  hm          Heightmap-Minimization (Wang y Hauser): lo que menos sube el mapa de alturas.
  q+sdf@L     candidatos de IR-BPP: nota de la red estandarizada - L * puntaje SDF-Pack estandarizado.
  q+hm@L      igual, con la subida del mapa de alturas.
  refina      IR-BPP elige; se prueba correrlo hasta 2 cm y girarlo 22,5 grados con el puntaje SDF-Pack.
"""
import numpy as np
import transforms3d
from scipy.ndimage import maximum_filter

DZ = 0.002          # m por voxel en z
TRUNC = 5           # cm
ZPV = 5             # voxeles de z por celda de 1 cm (1 cm / 2 mm)
N_ROT = 32
IRBPP_ROT = [0, 8, 16, 24, 4, 12, 20, 28]   # giros de IR-BPP en 1/32 de vuelta (como a5/refine.py)
W_SDF, W_REG, W_K = 2.5, 10.0, 1.0

_shots = {}


def shot(base, item, i):
    """(size m, abajo, arriba, mascara, n voxeles del objeto, voxeles de la caja envolvente) o None."""
    key = (id(base), item, i)
    if key not in _shots:
        from tools import extendMat, shot_item
        rot = transforms3d.euler.euler2mat(0, 0, 2 * np.pi * i / N_ROT, "sxyz")
        mesh = base.shapeDict[item][0].copy()
        mesh.apply_transform(extendMat(rot))
        size = np.round(mesh.extents, decimals=6)
        nx, ny = np.ceil(np.round(size[:2] / base.resolutionH, 6)).astype(int)
        sx, sy = base.space.heightmapC.shape
        if nx > sx or ny > sy:
            _shots[key] = None
        else:
            top, bottom, _, mask = shot_item(mesh, base.space.ray_origins, base.space.ray_directions, nx, ny)
            mask = mask.astype(bool)
            top = np.maximum(top, bottom)
            nvox = max(1.0, float(np.round((top - bottom)[mask] / DZ).sum()))
            box = nx * ny * max(1, int(np.ceil(np.round(size[2] / DZ, 6))))
            _shots[key] = (size, bottom, top, mask, nvox, box)
    return _shots[key]


def field(base):
    """Suma acumulada en z del TSDF (cm): forma (X, Y, KZ + 1)."""
    hm = base.space.heightmapC
    kz = int(round(base.bin_dimension[2] / DZ))
    level = np.clip(np.round(hm / DZ).astype(int), 0, kz)
    occ = np.arange(kz)[None, None, :] < level[:, :, None]
    p = TRUNC
    occ = np.pad(occ, ((p, p), (p, p), (p * ZPV, 0)), constant_values=True)   # paredes y piso
    occ = np.pad(occ, ((0, 0), (0, 0), (0, p * ZPV)), constant_values=False)  # arriba abierto
    d = np.full(occ.shape, float(TRUNC))
    for r in range(TRUNC - 1, 0, -1):
        d[maximum_filter(occ, size=(2 * r + 1, 2 * r + 1, 2 * ZPV * r + 1), mode="constant", cval=False)] = r
    d[occ] = 0.0
    d = d[p:-p, p:-p, p * ZPV:p * ZPV + kz]
    c = np.zeros(d.shape[:2] + (kz + 1,))
    np.cumsum(d, axis=2, out=c[:, :, 1:])
    return c


def features(base, item, i, xs, ys, csum=None):
    """Para el giro i (1/32 de vuelta) y posiciones (xs, ys) en celdas de 1 cm (esquina del objeto):
    dict con z (m), valido, sdf (TSDF medio, cm), hm (subida del mapa, m por celda), k, puntaje SDF-Pack."""
    s = shot(base, item, i)
    xs, ys = np.asarray(xs, int), np.asarray(ys, int)
    n = len(xs)
    out = {"z": np.zeros(n), "valido": np.zeros(n, bool), "sdf": np.zeros(n), "hm": np.zeros(n),
           "k": np.zeros(n), "puntaje": np.full(n, np.inf)}
    if s is None or n == 0:
        return out
    size, bottom, top, mask, nvox, box = s
    hm = base.space.heightmapC
    nx, ny = bottom.shape
    inside = (xs >= 0) & (ys >= 0) & (xs + nx <= hm.shape[0]) & (ys + ny <= hm.shape[1])
    xs, ys = np.where(inside, xs, 0), np.where(inside, ys, 0)
    cells = np.argwhere(mask)
    if len(cells) == 0:
        cells = np.argwhere(np.ones_like(mask))
    z = np.zeros(n)
    for a, b in cells:
        z = np.maximum(z, hm[xs + a, ys + b] - bottom[a, b])
    z = np.maximum(z, 0.0)
    kz = int(round(base.bin_dimension[2] / DZ))
    valid = inside & (np.round(z + size[2] - base.bin_dimension[2], 6) <= 0)
    if csum is None:
        csum = field(base)
    tot = np.zeros(n)
    cnt = np.zeros(n)
    rise = np.zeros(n)
    for a, b in cells:
        k0 = np.clip(np.round((z + bottom[a, b]) / DZ).astype(int), 0, kz)
        k1 = np.clip(np.round((z + top[a, b]) / DZ).astype(int), 0, kz)
        col = csum[xs + a, ys + b]
        tot += col[np.arange(n), k1] - col[np.arange(n), k0]
        cnt += k1 - k0
        rise += np.maximum(0.0, z + top[a, b] - hm[xs + a, ys + b])
    sdf = tot / np.maximum(cnt, 1)
    k = z / DZ
    reg = 1.0 - np.cbrt(nvox / box)
    out.update(z=z, valido=valid, sdf=sdf, hm=rise, k=k,
               puntaje=np.where(valid, W_K * k + W_SDF * sdf + W_REG * reg, np.inf))
    return out


def grid_choice(base, crit):
    """Mejor (z, giro, x, y) en la rejilla de 1 cm con los 8 giros de IR-BPP; None si no cabe en ninguna."""
    item, hm = base.next_item_ID, base.space.heightmapC
    csum = field(base)
    best, best_s = None, np.inf
    for i in IRBPP_ROT:
        s = shot(base, item, i)
        if s is None:
            continue
        nx, ny = s[1].shape
        X, Y = np.meshgrid(np.arange(hm.shape[0] - nx + 1), np.arange(hm.shape[1] - ny + 1), indexing="ij")
        f = features(base, item, i, X.ravel(), Y.ravel(), csum)
        sc = f["puntaje"] if crit == "sdfpack" else np.where(f["valido"], f["hm"] + 1e-4 * f["k"], np.inf)
        j = int(np.argmin(sc))
        if sc[j] < best_s:
            best_s, best = sc[j], (float(f["z"][j]), i, int(X.ravel()[j]), int(Y.ravel()[j]))
    return best


def candidate_features(base, idx, csum=None):
    """Medidas de los candidatos idx de IR-BPP (giro r, celda de 2 cm)."""
    c = base.candidates[idx]
    item = base.next_item_ID
    csum = field(base) if csum is None else csum
    out = {key: np.zeros(len(idx)) for key in ("sdf", "hm", "k", "puntaje")}
    out["valido"] = np.zeros(len(idx), bool)
    for r in np.unique(c[:, 0].astype(int)):
        sel = np.flatnonzero(c[:, 0].astype(int) == r)
        f = features(base, item, IRBPP_ROT[r], 2 * c[sel, 1].astype(int), 2 * c[sel, 2].astype(int), csum)
        for key in out:
            out[key][sel] = f[key]
    return out


def estd(v):
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.where(ok, 0.0, v)
    return (v - v[ok].mean()) / (v[ok].std() + 1e-9)


def q_choice(base, q, crit, lam):
    """q: notas de la red (-inf = no valido). Indice del candidato elegido."""
    idx = np.flatnonzero(np.isfinite(q))
    if len(idx) == 0 or lam == 0:
        return int(np.argmax(q))
    f = candidate_features(base, idx)
    m = f["puntaje"] if crit == "sdf" else np.where(f["valido"], f["hm"], np.inf)
    m = np.where(np.isfinite(m), m, np.nan)
    if np.isnan(m).all():
        return int(np.argmax(q))
    m = np.where(np.isnan(m), np.nanmax(m), m)  # sin medida valida: lo peor de los demas
    s = estd(q[idx]) - lam * estd(m)
    return int(idx[np.argmax(s)])


def refine_choice(base, action, shift=2, turns=(-4, 0, 4)):
    """Desde el candidato `action` de IR-BPP: (z, giro, x, y) con mejor puntaje SDF-Pack en el vecindario,
    o None si el original ya es el mejor."""
    r, lx, ly = base.candidates[action][:3].astype(int)
    item, i0, x0, y0 = base.next_item_ID, IRBPP_ROT[r], 2 * lx, 2 * ly
    csum = field(base)
    ref = features(base, item, i0, [x0], [y0], csum)["puntaje"][0]
    best, best_s = None, ref
    d = np.arange(-shift, shift + 1)
    DX, DY = np.meshgrid(d, d, indexing="ij")
    for t in turns:
        i = (i0 + t) % N_ROT
        if shot(base, item, i) is None:
            continue
        xs, ys = x0 + DX.ravel(), y0 + DY.ravel()
        f = features(base, item, i, xs, ys, csum)
        j = int(np.argmin(f["puntaje"]))
        if f["puntaje"][j] < best_s - 1e-9:
            best_s, best = f["puntaje"][j], (float(f["z"][j]), i, int(xs[j]), int(ys[j]))
    return best
