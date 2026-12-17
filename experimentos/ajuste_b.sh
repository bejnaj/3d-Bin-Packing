#!/usr/bin/env bash
# Ajuste B de plan_ajuste_red.md y su evaluacion. Relanzar este mismo archivo retoma donde quedo.
# Fijado antes de ver resultados: se evalua solo la red final en las cajas 41-100 contra E0 corrido igual (caja por
# caja). Pasa si sube al menos 1 punto sin contar el rescate.
cd "$(dirname "$0")/.."; PY=$HOME/miniconda3/envs/irbpp/bin/python; R=resultados/ajuste_b
exec 9> resultados/logs/ajuste_b.lock; flock -n 9 || { echo "ya esta corriendo"; exit 1; }
exec >> resultados/logs/ajuste_b_progreso.log 2>&1
echo "$(date '+%d-%m %H:%M') PARTE"
for intento in $(seq 20); do
  [ -s $R/resumen_ajuste.json ] && break
  $PY experimentos/ajustar_red.py --nombre ajuste_b --objetos 10000 --llenar 2000 --cada 1 --guardar-min 5 --dataset kitchen \
    --locmodel IR-BPP/models/kitchen_online.pt --resolutionA 0.02 --resolutionH 0.01 >> resultados/logs/ajuste_b.log 2>&1 9>&-
  c=$?; echo "$(date '+%d-%m %H:%M') ajuste termina con codigo $c (intento $intento)"
  [ $c = 143 ] && exit 143
  [ $c = 0 ] || sleep 60
done
[ -s $R/resumen_ajuste.json ] || { echo "ajuste FALLO"; tail -5 resultados/logs/ajuste_b.log; exit 1; }
export CUDA_VISIBLE_DEVICES= TRAMO=1
MODELO=$R/red_010000.pt experimentos/correr_tramos.sh ajuste_b_dev 41 100 --k 1 --rescue 32 9>&-
experimentos/correr_tramos.sh E0_dev 41 100 --k 1 --rescue 32 9>&-
$PY experimentos/comparar_dev.py ajuste_b_dev E0_dev
echo "$(date '+%d-%m %H:%M') FIN"
