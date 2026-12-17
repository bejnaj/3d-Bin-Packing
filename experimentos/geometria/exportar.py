"""Pasa un conjunto de IR-BPP (siluetas, volumenes, sorteo y secuencias de prueba) a un archivo binario para motor.c.
Uso: python exportar.py CONJUNTO GIROS SALIDA"""
import os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../IR-BPP"); nom, giros, sal = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
os.chdir(R); sys.path.insert(0, "."); sys.argv = ["x", "--evaluate", "--dataset", nom, "--resolutionRot", giros, "--resolutionA", "0.02", "--resolutionH", "0.01"]
import arguments, torch  # noqa: E402
arguments.shapeProcessing = lambda *a: None  # las nubes de puntos no hacen falta
args = arguments.get_args(); n = torch.load(args.dicPath); caja = float(np.prod(args.bin_dimension))
if nom == "kitchen":
    cat = {"objects": (0, 0.34), "concave": (1, 0.33), "board": (2, 0.33)}; grupo = {k: cat[n[k].split("/")[0]] for k in n}
else:
    g = sorted({v[:-6] for v in n.values()}); grupo = {k: (g.index(n[k][:-6]), 1.0 / len(g)) for k in n}
f = open(sal, "wb"); i32 = lambda *v: np.array(v, "<i4").tofile(f); f32 = lambda *v: np.array(v, "<f4").tofile(f)
K = sorted(n); assert K == list(range(len(K)))
i32(len(K), int(giros), len({grupo[k][0] for k in K}))
for k in K:
    i32(grupo[k][0]); f32(grupo[k][1], args.infoDict[k][0]["volume"] / caja)
    for r in range(int(giros)):
        T, B, mT, mB = args.shotInfo[k][r]; i32(*T.shape); f32(100 * float(np.round(args.shapeDict[k][r].extents[2], 6)))
        for a in (100 * T, 100 * B, mT, mB): np.ascontiguousarray(a, "<f4").tofile(f)
s = torch.load(args.test_name); s = s[:10000]; i32(len(s))
for q in s:
    q = [int(x) for x in q if x is not None][:100]; i32(len(q)); np.array(q, "<i4").tofile(f)
print(nom, len(K), "formas,", len({grupo[k][0] for k in K}), "grupos,", len(s), "secuencias")
