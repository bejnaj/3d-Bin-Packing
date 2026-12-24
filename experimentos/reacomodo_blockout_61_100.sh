#!/usr/bin/env bash
# Reacomodo en BlockOut, cajas 61-100, desde cero, fisica original. Mismo metodo y codigo que en 41-60, sin ajustes.
# Regla, fijada el 24-12 antes de ver resultados: metodo - control >= +1 punto y > 2 errores estandar, SOLO con estas 40 cajas
# (no se suman las 41-60, que dieron +1,21 +- 0,62). Si pasa, se confirma en 101-200. Relanzable: salta las cajas terminadas.
# Uso: systemd-run --user --unit=reac-blockout61 --collect --working-directory=$PWD -p MemoryMax=9G -p MemorySwapMax=2G \
#        --setenv=PATH=$PATH --setenv=HOME=$HOME experimentos/reacomodo_blockout_61_100.sh
cd "$(dirname "$0")/.."; exec >> resultados/logs/reac_blockout61_progreso.log 2>&1
export CUDA_VISIBLE_DEVICES= DATOS=blockout GIROS=4 TRAMO=1 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
echo "$(date '+%d-%m %H:%M') PARTE"
PARALELO=3 experimentos/correr_tramos.sh blockout61_E0_rescate 61 100 --k 1 --rescue 32
PARALELO=3 experimentos/correr_tramos.sh blockout61_reac_asentar 61 100 --k 1 --rescue 32 --rearrange 1 --solo-asentar
PARALELO=3 experimentos/correr_tramos.sh blockout61_reac_metodo 61 100 --k 1 --rescue 32 --rearrange 12 --asentar-primero
n=$(cat resultados/blockout61_{E0_rescate,reac_asentar,reac_metodo}/t*/episodios.csv | grep -c '^[0-9]')
[ "$n" = 120 ] || { echo "INCOMPLETO: $n de 120 corridas"; exit 1; }
# En cada bloque vale la linea "frente a IR-BPP + rescate" (compara la utilizacion final de las dos corridas).
echo "== metodo vs control"; python3 experimentos/comparar_dev.py blockout61_reac_metodo blockout61_reac_asentar
echo "== metodo vs IR-BPP + rescate"; python3 experimentos/comparar_dev.py blockout61_reac_metodo blockout61_E0_rescate
echo "== control vs IR-BPP + rescate"; python3 experimentos/comparar_dev.py blockout61_reac_asentar blockout61_E0_rescate
echo "$(date '+%d-%m %H:%M') FIN"
