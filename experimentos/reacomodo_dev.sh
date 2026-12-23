#!/usr/bin/env bash
# Reacomodo con física en las cajas ya cerradas (exploración). Se puede relanzar: salta las cajas terminadas.
# Cada proceso llega a 3,6 GB: máximo 2 a la vez con 16 GB (con 6 se quedó sin memoria el 22-12).
# Uso: systemd-run --user --unit=reac-dev --working-directory=$PWD -p MemoryMax=9G -p MemorySwapMax=2G \
#        --setenv=PATH=$PATH --setenv=HOME=$HOME experimentos/reacomodo_dev.sh [DESDE] [HASTA]
cd "$(dirname "$0")/.."
export TRAMO=1 PARALELO=${PARALELO:-2} MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
exec experimentos/correr_tramos.sh reac_dev_cierre "${1:-41}" "${2:-60}" --k 1 --rescue 32 --rearrange 12 \
  --desde-cierre cierres_dev >> resultados/logs/reac_dev_progreso.log 2>&1
