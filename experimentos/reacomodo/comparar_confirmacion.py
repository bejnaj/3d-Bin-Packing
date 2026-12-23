"""Confirmación 101-200: método (asentar + mover) contra control (asentar) y contra E0_101_200, caja por caja."""
import csv
import statistics as st


def lee(run, s, col="utilizacion"):
    try:
        with open(f"resultados/{run}/t{s:04d}/episodios.csv") as f:
            return 100 * float(next(csv.DictReader(f))[col])
    except (FileNotFoundError, StopIteration):
        return None


F = [(s, lee("reac_conf_metodo", s), lee("reac_conf_asentar", s), lee("E0_101_200", s)) for s in range(101, 201)]
for nombre, i, j in (("metodo - asentar", 1, 2), ("metodo - IR-BPP+rescate", 1, 3), ("asentar - IR-BPP+rescate", 2, 3)):
    d = [f[i] - f[j] for f in F if f[i] is not None and f[j] is not None]
    if len(d) > 1:
        print("%-26s n=%d  %+.2f ± %.2f  mejor %d / peor %d / igual %d" % (nombre, len(d), st.mean(d), st.stdev(d) / len(d) ** .5,
              sum(x > 1e-6 for x in d), sum(x < -1e-6 for x in d), sum(abs(x) <= 1e-6 for x in d)))
# Control: antes del primer reintento la caja debe ser igual a la referencia.
for run in ("reac_conf_metodo", "reac_conf_asentar"):
    m = [s for s, *_, e in F if e is not None and (u := lee(run, s, "util_sin_reacomodo")) is not None and abs(u - e) > 1e-4]
    print(run, "cajas que no parten igual que E0:", m)
