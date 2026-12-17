#!/usr/bin/env bash
# Cajas enteras con fisica rapida y local contra la completa (rescate_dev, columna sin rescate), Kitchen 41-60.
# Sirve para probar ideas si la media difiere a lo mas en 1 punto. Relanzar retoma.
cd "$(dirname "$0")/.."; exec >> resultados/logs/fisicas_cajas.log 2>&1
while pgrep -f comparar_fisicas.py >/dev/null; do sleep 10; done
export CUDA_VISIBLE_DEVICES= PARALELO=2
for f in fast local; do
  t0=$SECONDS; experimentos/correr_tramos.sh fisica_$f 41 60 --k 1 --physics $f
  echo "== $f: $((SECONDS - t0)) s"; python3 experimentos/comparar_dev.py fisica_$f
done
echo FIN
