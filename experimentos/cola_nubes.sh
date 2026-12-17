#!/usr/bin/env bash
# Corregir las nubes de puntos que no calzan con la malla, cajas de desarrollo 41-60. Relanzar para retomar.
# Regla fijada antes de ver resultados: pasa a las cajas 1-40 si sube al menos 1 punto sin contar el rescate.
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES= PARALELO=4
exec >> resultados/logs/nubes_progreso.log 2>&1
experimentos/correr_tramos.sh nubes 41 60 --k 1 --fix-clouds --rescue 32
python3 experimentos/comparar_dev.py nubes
echo FIN
