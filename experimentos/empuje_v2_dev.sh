#!/usr/bin/env bash
# Empuje v2 (criterio Q + filtro de 10 grados) en las cajas 41-60, umbral 0,02 y 0,05. Relanzar retoma.
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES= TRAMO=1 PUSH_VERBOSE=1 PARALELO=2
PY=$HOME/miniconda3/envs/irbpp/bin/python
exec >> resultados/logs/empuje_v2_progreso.log 2>&1
echo "$(date '+%d-%m %H:%M') DEV PARTE"
for g in 0.02 0.05; do
  experimentos/correr_tramos.sh empuje_v2_q${g#0.} 41 60 --k 1 --rescue 32 --push-speeds 3,10 \
    --push-crit q --push-min-gain $g --push-max-tilt 10 &
done
wait
for g in 02 05; do $PY experimentos/comparar_dev.py empuje_v2_q$g E0_dev; done
echo "$(date '+%d-%m %H:%M') DEV FIN"
