#!/usr/bin/env bash
# Empuje v2 (21-12): prueba en las cajas 41 y 45 (las peores de la v1). Relanzar retoma.
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES= TRAMO=1 PUSH_VERBOSE=1 PARALELO=2
exec >> resultados/logs/empuje_v2_progreso.log 2>&1
echo "$(date '+%d-%m %H:%M') PARTE"
for c in "q 0.02" "hm 0.05"; do set -- $c
  for s in 41 45; do
    experimentos/correr_tramos.sh empuje_v2_$1 $s $s --k 1 --rescue 32 --push-speeds 3,10 \
      --push-crit $1 --push-min-gain $2 --push-max-tilt 10 &
  done
done
wait
echo "$(date '+%d-%m %H:%M') FIN"
