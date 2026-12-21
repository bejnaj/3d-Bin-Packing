#!/usr/bin/env bash
# Espera a que termine el empuje (unidad ideas) y compara con E0_dev. Si quedaron cajas fallidas, las repite.
cd "$(dirname "$0")/.."; PY=$HOME/miniconda3/envs/irbpp/bin/python
exec >> resultados/logs/cola_ideas_progreso.log 2>&1
while systemctl --user is-active -q ideas; do sleep 60; done
CUDA_VISIBLE_DEVICES= TRAMO=1 experimentos/correr_tramos.sh empuje_dev 41 60 --k 1 --rescue 32 --push-speeds 3,10
$PY experimentos/comparar_dev.py empuje_dev E0_dev
echo "$(date '+%d-%m %H:%M') empuje FIN"
