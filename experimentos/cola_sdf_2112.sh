#!/usr/bin/env bash
# Paso 2 de cola_ideas_1912.sh corrido aparte (21-12), en paralelo al empuje y al ajuste B v2. Relanzar retoma.
cd "$(dirname "$0")/.."; PY=$HOME/miniconda3/envs/irbpp/bin/python
exec 7> resultados/logs/cola_sdf.lock; flock -n 7 || { echo "ya esta corriendo"; exit 1; }
exec >> resultados/logs/cola_ideas_progreso.log 2>&1
F='PyBullet\|switched\|Warning\|_methods\|pybullet build'
V="sdfpack hm refina q+sdf@0.1 q+sdf@0.25 q+sdf@0.5 q+hm@0.25"
for d in kitchen blockout general abc; do
  P=${P_SDF:-2}; [ $d = general ] || [ $d = abc ] && P=1   # General y ABC: ~4 GB por proceso
  echo "$(date '+%d-%m %H:%M') sdf $d parte ($P procesos)"
  FISICA=fast $PY experimentos/geometria/barrido_sdf.py $d 41 60 $P $V 2>&1 7>&- | grep --line-buffered -v "$F" \
    >> resultados/logs/sdf_${d}_fast.log
  echo "$(date '+%d-%m %H:%M') sdf $d termina"
done
