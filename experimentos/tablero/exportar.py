"""BlockOut como tablero 5x5x5: pasa las piezas a cubos de 6 cm y guarda piezas y secuencias de prueba en texto."""
import os, sys
import numpy as np, torch, trimesh
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../IR-BPP/dataset/blockout/")
n = torch.load(R + "id2shape.pt"); out = open(sys.argv[1], "w")
forma = lambda f: os.path.basename(f).rsplit("_", 1)[0]
grupos = sorted({forma(f) for f in n.values()})
out.write("%d %d\n" % (len(n), len(grupos)))
for k in sorted(n):
    m = trimesh.load(R + "shape_vhacd/" + n[k], force="mesh", process=False)
    d = np.round(m.extents / 0.06).astype(int); assert np.abs(m.extents - d * 0.06).max() < 0.008, (n[k], m.extents)
    c = np.zeros(d, int)
    partes = trimesh.load(R + "shape_vhacd/" + n[k], force="mesh", process=False).split(only_watertight=False)
    paso = m.extents / d
    for i in np.ndindex(*d):  # un cubo esta ocupado si su centro cae dentro de alguna parte convexa
        x = m.bounds[0] + (np.array(i) + 0.5) * paso
        c[i] = any((np.einsum("ij,ij->i", x - p.triangles_center, p.face_normals) < 1e-6).all() for p in map(lambda q: q.convex_hull, partes))
    v = m.volume / 0.06 ** 3
    print(k, n[k], d, "cubos", c.sum(), "volumen/cubo %.3f" % v)
    out.write("%d %d %d %d %.6f\n" % (grupos.index(forma(n[k])), *d, m.volume / (0.32 * 0.32 * 0.30)) + " ".join(map(str, c.ravel())) + "\n")
s = torch.load(R + "test_sequence.pt"); print(len(s), len(s[0]), s[0][:5])
out.write("%d\n" % len(s))
for q in s:
    q = [int(x) for x in q]; out.write("%d " % len(q) + " ".join(map(str, q)) + "\n")
