#!/usr/bin/env bash
# Ideas del 19-12, en orden de probabilidad de mejorar. Relanzar este mismo archivo retoma donde quedo
# (cada paso guarda caja por caja; tras apagar el PC solo se repiten las cajas que estaban a medias).
#   systemd-run --user --unit=ideas --collect ~/3d-Bin-Packing/experimentos/cola_ideas_1912.sh
# Etapa de desarrollo: cajas 41-60. Lo que de senal se confirma despues en 101-200 (no automatico).
cd "$(dirname "$0")/.."; PY=$HOME/miniconda3/envs/irbpp/bin/python
exec 8> resultados/logs/cola_ideas.lock; flock -n 8 || { echo "ya esta corriendo"; exit 1; }
exec >> resultados/logs/cola_ideas_progreso.log 2>&1
echo "$(date '+%d-%m %H:%M') PARTE"
F='PyBullet\|switched\|Warning\|_methods\|pybullet build'

# 1) Empujar tras colocar (#4): fisica completa, CPU y rescate como E0_dev, para comparar caja por caja.
CUDA_VISIBLE_DEVICES= TRAMO=1 experimentos/correr_tramos.sh empuje_dev 41 60 --k 1 --rescue 32 --push-speeds 3,10 8>&-
$PY experimentos/comparar_dev.py empuje_dev E0_dev

# 2) TSDF + Q (#1), SDF-Pack puro (#2), HM y corregir la pose con TSDF (#3): fisica rapida, sin rescate.
V="sdfpack hm refina q+sdf@0.1 q+sdf@0.25 q+sdf@0.5 q+hm@0.25"
for d in kitchen blockout general abc; do
  P=3; [ $d = general ] || [ $d = abc ] && P=2   # General y ABC: ~4 GB por proceso
  FISICA=fast $PY experimentos/geometria/barrido_sdf.py $d 41 60 $P $V 2>&1 8>&- | grep --line-buffered -v "$F" \
    >> resultados/logs/sdf_${d}_fast.log
done

# 3) Ajuste B v2 (#5): tiene su propia cola y su propio registro (resultados/logs/ajuste_b2_progreso.log).
experimentos/ajuste_b2.sh 8>&-
echo "$(date '+%d-%m %H:%M') FIN"
