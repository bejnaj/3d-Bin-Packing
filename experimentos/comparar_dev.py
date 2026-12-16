"""Compara una corrida con IR-BPP en las mismas cajas de desarrollo.
Uso: python experimentos/comparar_dev.py NOMBRE [BASE]   (BASE: rescate_dev, que guarda IR-BPP sin y con rescate)"""
import csv, glob, sys
from statistics import mean, stdev
def util(c, k): return {int(r["secuencia"]): 100 * float(r[k]) for f in glob.glob("resultados/%s/t*/episodios.csv" % c) for r in csv.DictReader(open(f))}
n, b = sys.argv[1], (sys.argv[2:] or ["rescate_dev"])[0]
for txt, kn, kb in (("con rescate, frente a IR-BPP", "utilizacion", "util_sin_rescate"),
                    ("con rescate, frente a IR-BPP + rescate", "utilizacion", "utilizacion"),
                    ("sin rescate, frente a IR-BPP", "util_sin_rescate", "util_sin_rescate")):
    x, y = util(n, kn), util(b, kb); s = sorted(set(x) & set(y)); d = [round(x[i] - y[i], 9) for i in s]
    m, se = mean(d), stdev(d) / len(d) ** .5
    print("%s (%d cajas): %.2f vs %.2f, diferencia %+.2f +- %.2f; mejor %d, peor %d, igual %d -> %s" % (
        txt, len(s), mean(x[i] for i in s), mean(y[i] for i in s), m, se, sum(v > 0 for v in d), sum(v < 0 for v in d), d.count(0),
        "MEJORA" if m > 2 * se else "EMPEORA" if m < -2 * se else "sin diferencia clara"))
