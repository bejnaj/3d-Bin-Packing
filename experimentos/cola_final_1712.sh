#!/usr/bin/env bash
# BlockOut 41-60 con la fisica original: pesos aprendidos contra IR-BPP, caja por caja. Relanzar retoma.
# Con APAGAR=1, avisa y apaga el PC 10 minutos despues de terminar (cancelar: systemctl --user stop final).
cd "$(dirname "$0")/.."; exec >> resultados/logs/blockout_final.log 2>&1
echo "$(date '+%d-%m %H:%M') PARTE"; export CUDA_VISIBLE_DEVICES= DATOS=blockout GIROS=4 TRAMO=1
while systemctl --user is-active -q blockout && [ "$(ls resultados/blockout_E0/*/resumen.json 2>/dev/null | wc -l)" -lt 20 ]; do sleep 10; done
systemctl --user stop blockout
experimentos/correr_tramos.sh blockout_E0 41 60 --k 1
experimentos/correr_tramos.sh blockout_geo 41 60 --k 1 --geo-weights resultados/geometria/cem_blockout.fin --geo-data resultados/geometria/blockout.bin
python3 experimentos/comparar_dev.py blockout_geo blockout_E0
echo "$(date '+%d-%m %H:%M') FIN"; sync
[ "${APAGAR:-0}" = 1 ] || exit 0
notify-send -u critical "Experimentos terminados" "El PC se apaga en 10 minutos. Para cancelar: systemctl --user stop final" || true
sleep 600; echo "$(date '+%d-%m %H:%M') APAGA"; sync; systemctl poweroff || sudo -n systemctl poweroff
