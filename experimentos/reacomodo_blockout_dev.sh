#!/usr/bin/env bash
# Reacomodo en BlockOut, exploracion: cajas 41-60, desde cero, fisica original. Mismo metodo que en Kitchen (commit 5cc794a), sin ajustes.
#   blockout_E0_rescate:   IR-BPP + rescate (referencia)
#   blockout_reac_asentar: control, referencia + solo asentar
#   blockout_reac_metodo:  referencia + asentar + mover un objeto
# Regla, fijada el 24-12 antes de ver resultados: metodo - control >= +1 punto y > 2 errores estandar, con las 20 cajas.
# Si pasa, se confirma en 101-200. Relanzable: salta las cajas terminadas.
# Uso: systemd-run --user --unit=reac-blockout --collect --working-directory=$PWD -p MemoryMax=9G -p MemorySwapMax=2G \
#        --setenv=PATH=$PATH --setenv=HOME=$HOME experimentos/reacomodo_blockout_dev.sh
cd "$(dirname "$0")/.."; exec >> resultados/logs/reac_blockout_progreso.log 2>&1
export CUDA_VISIBLE_DEVICES= DATOS=blockout GIROS=4 TRAMO=1 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
echo "$(date '+%d-%m %H:%M') PARTE"
PARALELO=3 experimentos/correr_tramos.sh blockout_E0_rescate 41 60 --k 1 --rescue 32
PARALELO=3 experimentos/correr_tramos.sh blockout_reac_asentar 41 60 --k 1 --rescue 32 --rearrange 1 --solo-asentar
PARALELO=2 experimentos/correr_tramos.sh blockout_reac_metodo 41 60 --k 1 --rescue 32 --rearrange 12 --asentar-primero
n=$(cat resultados/blockout_{E0_rescate,reac_asentar,reac_metodo}/t*/episodios.csv | grep -c '^[0-9]')
[ "$n" = 60 ] || { echo "INCOMPLETO: $n de 60 corridas"; exit 1; }
# En cada bloque vale la linea "frente a IR-BPP + rescate" (compara la utilizacion final de las dos corridas).
echo "== metodo vs control"; python3 experimentos/comparar_dev.py blockout_reac_metodo blockout_reac_asentar
echo "== metodo vs IR-BPP + rescate"; python3 experimentos/comparar_dev.py blockout_reac_metodo blockout_E0_rescate
echo "== control vs IR-BPP + rescate"; python3 experimentos/comparar_dev.py blockout_reac_asentar blockout_E0_rescate
echo "$(date '+%d-%m %H:%M') FIN"
