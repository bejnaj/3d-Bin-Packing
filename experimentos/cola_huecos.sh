#!/usr/bin/env bash
# Red + huecos: elige el peso en las secuencias 41-60 y lo evalua en las 1-40 (que tienen E0).
# Se puede relanzar: se salta los tramos terminados.
cd "$(dirname "$0")/.."
exec >> resultados/logs/huecos_progreso.log 2>&1  # registro propio: no depende de una shell abierta
# Esperar las primeras 20 cajas de A1 y detener el resto.
while systemctl --user is-active -q a1-estados; do
  n=$(ls resultados/A1_kitchen/t00{01,06,11,16}/resumen.json 2>/dev/null | wc -l)
  [ "$n" -ge 4 ] && { echo "$(date +%H:%M) A1 llego a 20, se detiene"; systemctl --user stop a1-estados; break; }
  sleep 20
done
for w in 0.3 1 3; do echo "== peso $w, 41-60"; experimentos/correr_tramos.sh "huecos_w${w}" 41 60 --k 1 --void-weight $w; done
mejor=$(python3 - <<'P'
import csv, glob, sys
m = {}
for w in ("0.3", "1", "3"):
    u = [float(r["utilizacion"]) for f in glob.glob(f"resultados/huecos_w{w}/t00[45]*/episodios.csv") for r in csv.DictReader(open(f))]
    if len(u) == 20:
        m[w] = sum(u) / 20
    print(w, len(u), m.get(w), file=sys.stderr)
print(max(m, key=m.get) if len(m) == 3 else "")
P
)
[ -z "$mejor" ] && { echo "Faltan tramos: no se elige peso"; exit 1; }
echo "== mejor peso: $mejor, 1-40"
experimentos/correr_tramos.sh "huecos_w${mejor}" 1 40 --k 1 --void-weight "$mejor"
