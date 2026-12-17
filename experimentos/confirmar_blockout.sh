#!/usr/bin/env bash
# Confirmar los pesos aprendidos en BlockOut: cajas nuevas 101-200, fisica original, contra IR-BPP. Relanzar retoma.
# Fijado antes de ver resultados (17-12): se decide solo con las 100 cajas completas, sin mezclar las 41-60.
# Es mejora si la diferencia media supera 2 errores estandar; se informa aparte si llega a +2 puntos.
cd "$(dirname "$0")/.."; exec >> resultados/logs/confirmar_blockout.log 2>&1
exec 9> resultados/logs/confirmar_blockout.lock; flock -n 9 || { echo "ya esta corriendo"; exit 1; }
echo "$(date '+%d-%m %H:%M') PARTE"; export CUDA_VISIBLE_DEVICES= DATOS=blockout GIROS=4 TRAMO=1
for d in 101 121 141 161 181; do
  experimentos/correr_tramos.sh conf_blockout_E0 $d $((d + 19)) --k 1 9>&-
  experimentos/correr_tramos.sh conf_blockout_geo $d $((d + 19)) --k 1 --geo-weights resultados/geometria/cem_blockout.fin --geo-data resultados/geometria/blockout.bin 9>&-
done
n=$(cat resultados/conf_blockout_{E0,geo}/*/episodios.csv | grep -c '^[0-9]')
[ "$n" = 200 ] || { echo "INCOMPLETO: $n de 200 corridas"; exit 1; }
python3 experimentos/comparar_dev.py conf_blockout_geo conf_blockout_E0
echo "$(date '+%d-%m %H:%M') FIN"
