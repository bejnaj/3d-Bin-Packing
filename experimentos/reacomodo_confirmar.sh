#!/usr/bin/env bash
# Confirmación del reacomodo en 101-200, desde cero y con física completa. Método fijo desde el 23-12-2026.
#   reac_conf_metodo:  IR-BPP + rescate + asentar + mover un objeto
#   reac_conf_asentar: control, IR-BPP + rescate + asentar
# Referencia sin ninguno de los dos: E0_101_200. Relanzable: salta las cajas terminadas. Máximo 2 procesos.
# Regla: método - control >= +1 punto y > 2 errores estándar.
# Uso: systemd-run --user --unit=reac-conf --collect --working-directory=$PWD -p MemoryMax=9G -p MemorySwapMax=2G \
#        --setenv=PATH=$PATH --setenv=HOME=$HOME experimentos/reacomodo_confirmar.sh
cd "$(dirname "$0")/.."
export TRAMO=1 PARALELO=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
for b in 101 121 141 161 181; do  # por bloques, para tener parejas completas desde temprano
  experimentos/correr_tramos.sh reac_conf_metodo $b $((b+19)) --k 1 --rescue 32 --rearrange 12 --asentar-primero \
    >> resultados/logs/reac_conf_progreso.log 2>&1
  experimentos/correr_tramos.sh reac_conf_asentar $b $((b+19)) --k 1 --rescue 32 --rearrange 1 --solo-asentar \
    >> resultados/logs/reac_conf_progreso.log 2>&1
done
