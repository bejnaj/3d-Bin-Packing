#!/usr/bin/env bash
# BlockOut, cajas 41-60: IR-BPP original (esperado cerca de 71 %) y el ruido al mover 1 mm el primer objeto.
# Espera a que terminen las pruebas de fisicas y geometria. Guarda caja por caja; relanzar este archivo retoma.
cd "$(dirname "$0")/.."; exec >> resultados/logs/blockout_progreso.log 2>&1
echo "$(date '+%d-%m %H:%M') en cola"
while systemctl --user is-active -q geometria || systemctl --user is-active -q fisicas; do sleep 30; done
echo "$(date '+%d-%m %H:%M') PARTE"
export CUDA_VISIBLE_DEVICES= DATOS=blockout GIROS=4 TRAMO=1
experimentos/correr_tramos.sh blockout_E0 41 60 --k 1
experimentos/correr_tramos.sh blockout_1mm 41 60 --k 1 --perturb 0.001
python3 experimentos/comparar_dev.py blockout_1mm blockout_E0
echo "$(date '+%d-%m %H:%M') FIN"
