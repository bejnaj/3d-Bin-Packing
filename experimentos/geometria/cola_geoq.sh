#!/usr/bin/env bash
# Kitchen: aprender pesos Q + medidas sin fisica (cajas 5001+) y probarlos en 1001-1060 contra IR-BPP (pesos 0).
# Tras un corte: systemd-run --user --unit=geoq --collect ~/3d-Bin-Packing/experimentos/geometria/cola_geoq.sh
cd "$(dirname "$0")/../.."; R=resultados/geoq_kitchen; mkdir -p $R; exec >> $R/progreso.log 2>&1
PY=$HOME/miniconda3/envs/irbpp/bin/python; A=experimentos/geometria/aprender_q.py
echo "== $(date '+%d-%m %H:%M') inicio"
$PY $A kitchen $R --vueltas 20 --poblacion 20 --cajas 32 --procesos 4 --sigma 0.25 2>&1 | grep --line-buffered -E "vuelta|PESOS|Error|error" | tee $R/cem.txt
P=$(grep PESOS $R/cem.txt | tail -n 1 | cut -d' ' -f2-)
[ -n "$P" ] || { echo "sin pesos"; exit 1; }
mkdir -p $R/ver_irbpp $R/ver_geoq
$PY $A kitchen $R/ver_irbpp --probar 1001 1060 --procesos 4 2>&1 | grep cajas | sed 's/^/IR-BPP sin fisica: /'
$PY $A kitchen $R/ver_geoq --probar 1001 1060 --procesos 4 --pesos $P 2>&1 | grep cajas | sed 's/^/Q + medidas sin fisica: /'
echo "== $(date '+%d-%m %H:%M') FIN"
