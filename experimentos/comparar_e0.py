"""Compara una corrida por tramos con E0 en las mismas secuencias.

    python experimentos/comparar_e0.py giros4
"""
import csv
import glob
import os
import statistics as st
import sys

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados")


def leer(patron):
    return {int(r["secuencia"]): r for f in glob.glob(os.path.join(R, patron)) for r in csv.DictReader(open(f))}


e0 = {**leer("E0r_kitchen_20_p*/episodios.csv"), **leer("E0r_kitchen_200/t*/episodios.csv")}
x = leer(sys.argv[1] + "/t*/episodios.csv")
comunes = sorted(set(e0) & set(x))
u = lambda d, s: 100 * float(d[s]["utilizacion"])  # noqa: E731
dif = [u(x, s) - u(e0, s) for s in comunes]
for s, d in zip(comunes, dif):
    print("{:4d}  E0 {:5.1f}  {:5.1f}  {:+6.1f}".format(s, u(e0, s), u(x, s), d))
n = len(dif)
ee = st.stdev(dif) / n ** 0.5
obj = sum(int(x[s]["objetos"]) for s in comunes)
print("{} secuencias: E0 {:.2f}, {} {:.2f}, diferencia {:+.2f} +- {:.2f} (error estandar)".format(
    n, st.mean(u(e0, s) for s in comunes), sys.argv[1], st.mean(u(x, s) for s in comunes), st.mean(dif), ee))
print("mejor {}, peor {}, igual {}".format(sum(d > 1e-6 for d in dif), sum(d < -1e-6 for d in dif),
                                           sum(abs(d) <= 1e-6 for d in dif)))
print("decisiones cambiadas {:.0f} %".format(100 * sum(int(x[s]["cambios_vs_irbpp"]) for s in comunes) / obj))
if "giros_de_acuerdo" in x[comunes[0]]:
    print("giros que eligen lo mismo que la vista original {:.0f} %".format(
        100 * sum(int(x[s]["giros_de_acuerdo"]) for s in comunes) / (3 * obj)))
