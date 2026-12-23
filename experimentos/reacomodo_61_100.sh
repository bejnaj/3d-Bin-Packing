#!/usr/bin/env bash
# Cajas 61-100 desde los cierres guardados: primero el control (solo asentar), luego el reacomodo. Relanzable.
# Uso: systemd-run --user --unit=reac-61 --working-directory=$PWD -p MemoryMax=9G -p MemorySwapMax=2G \
#        --setenv=PATH=$PATH --setenv=HOME=$HOME experimentos/reacomodo_61_100.sh
cd "$(dirname "$0")/.."
export TRAMO=1 PARALELO=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
experimentos/correr_tramos.sh reac_control_asentar 61 100 --k 1 --rescue 32 --rearrange 1 --solo-asentar \
  --desde-cierre cierres_dev >> resultados/logs/reac_control_progreso.log 2>&1
experimentos/reacomodo_dev.sh 61 100
