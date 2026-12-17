#!/usr/bin/env bash
# Etapa 0 de plan_ajuste_red.md: ajuste corto de 2000 objetos (fisica congelada) y comparacion en 40 cajas de desarrollo.
cd "$(dirname "$0")/.."; PY=$HOME/miniconda3/envs/irbpp/bin/python
while pgrep -f 'python experimentos/caras_apoyo.py' >/dev/null; do sleep 5; done
echo "$(date +%H:%M) ajuste"
$PY experimentos/ajustar_red.py --nombre etapa0_ajuste --objetos 2000 --llenar 500 --cada 4 --dataset kitchen \
  --locmodel IR-BPP/models/kitchen_online.pt --resolutionA 0.02 --resolutionH 0.01 --only-simulate-current \
  > resultados/logs/etapa0_ajuste.log 2>&1 || { echo "ajuste FALLO"; tail -5 resultados/logs/etapa0_ajuste.log; exit 1; }
grep -E 'AVANCE|LISTO' resultados/logs/etapa0_ajuste.log | tail -3
export CUDA_VISIBLE_DEVICES=
experimentos/correr_tramos.sh etapa0_E0 1001 1040 --k 1 --only-simulate-current
MODELO=resultados/etapa0_ajuste/red_002000.pt experimentos/correr_tramos.sh etapa0_red 1001 1040 --k 1 --only-simulate-current
$PY experimentos/comparar_dev.py etapa0_red etapa0_E0
