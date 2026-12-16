"""Cuanto baja cada objeto con el ajuste fino y que pasa con la utilizacion.
Uso: python experimentos/afinado_analizar.py CARPETA [CARPETA_BASE]  (base: corrida con util_sin_rescate)"""
import csv, glob, json, sys
import numpy as np
car = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
R = [r for f in sorted(glob.glob("resultados/%s/**/afinado_*.json" % car, recursive=True)) for r in json.load(open(f))]
ch = [r for r in R if "afinado" in r]
ok = [r for r in ch if r["afinado"]["adentro"] and r["original"]["adentro"]]
print("%d objetos, afinados %d (%.0f %%)" % (len(R), len(ch), 100 * len(ch) / len(R)))
print("se salieron de la caja: original %d, afinado %d" % tuple(sum(not r[k]["adentro"] for r in ch) for k in ("original", "afinado")))
print("baja prevista por la grilla: %.1f mm" % (1000 * np.mean([r["z0"] - r["z"] for r in ch])))
for k, n in (("base", "base del objeto"), ("tope", "tope del objeto"), ("altura_media", "altura media de la caja")):
    d = 1000 * np.array([r["original"][k] - r["afinado"][k] for r in ok])
    print("%s, despues de la fisica: baja %.2f +- %.2f mm (mediana %.2f)" % (n, d.mean(), d.std(ddof=1) / len(d) ** .5, np.median(d)))
def util(c, col):
    return {int(r["secuencia"]): 100 * float(r[col]) for f in glob.glob("resultados/%s/**/episodios.csv" % c, recursive=True) for r in csv.DictReader(open(f))}
if ref:
    a, b = util(car, "utilizacion"), util(ref, "util_sin_rescate"); s = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in s])
    print("%d cajas: IR-BPP %.2f, afinado %.2f, diferencia %+.2f +- %.2f; mejor %d, peor %d" % (
        len(s), np.mean([b[i] for i in s]), np.mean([a[i] for i in s]), d.mean(), d.std(ddof=1) / len(d) ** .5 if len(d) > 1 else 0, (d > 0).sum(), (d < 0).sum()))
