#!/usr/bin/env bash
# Elegir la cara de apoyo en todos los objetos, cajas de desarrollo 41-60. Relanzar para retomar.
# Regla fijada antes de ver resultados: pasa a las cajas 1-40 la variante que suba al menos 1 punto sin contar el rescate.
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES= PARALELO=3
exec >> resultados/logs/caras_progreso.log 2>&1
for m in q low; do
  experimentos/correr_tramos.sh caras_$m 41 60 --k 1 --faces $m --rescue 32
  echo "== $m"; python3 experimentos/comparar_dev.py caras_$m
done
echo FIN
