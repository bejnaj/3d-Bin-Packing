#!/usr/bin/env bash
# Pedido del usuario el 21-12: apagar el PC cuando termine el empuje v2 (umbrales 0,02 y 0,05, cajas 41-60).
# 1) Espera a que terminen las tres unidades del empuje. 2) Si a un umbral le faltan cajas (alguna falló),
# corre el corredor extra para completarlas (hasta 2 intentos). 3) Guarda la comparación con IR-BPP en
# resultados/logs/empuje_v2_final.txt. 4) Apaga el PC.
cd "$(dirname "$0")/.."; PY=$HOME/miniconda3/envs/irbpp/bin/python
LOG=resultados/logs/empuje_v2_final.txt
cajas() { cat resultados/empuje_v2_q$1/t00*/episodios.csv 2>/dev/null | grep -vc '^secuencia'; }
echo "$(date '+%d-%m %H:%M') esperando el fin del empuje v2" >> resultados/logs/empuje_v2_progreso.log
while systemctl --user is-active -q empuje-v2-dev || systemctl --user is-active -q empuje-v2-extra05 || systemctl --user is-active -q empuje-v2-extra02; do
  sleep 120
done
for intento in 1 2; do
  for u in 02 05; do
    n=$(cajas $u)
    if [ "$n" -lt 20 ]; then
      # Con todo detenido, una caja sin fila de resultado quedó a medias: liberarla para que se repita.
      for s in $(seq 41 60); do
        t=$(printf 't%04d' $s); d=resultados/empuje_v2_q$u/$t; l=resultados/logs/empuje_v2_q$u/$t.log
        if [ ! -s "$d/episodios.csv" ] || [ "$(wc -l < "$d/episodios.csv")" -lt 2 ]; then
          rm -rf "$d"; [ -f "$l" ] && mv "$l" "$l.fallo.$intento"
        fi
      done
      echo "$(date '+%d-%m %H:%M') umbral 0,$u con $n/20 cajas: completo las que faltan (intento $intento)" >> resultados/logs/empuje_v2_progreso.log
      experimentos/empuje_v2_extra.sh $u 4
    fi
  done
done
{
  echo "Empuje v2 (nota Q del objeto siguiente + filtro de 10°), Kitchen cajas 41-60, física completa, frente a E0_dev"
  echo "Terminado: $(date '+%d-%m-%Y %H:%M')"
  for u in 02 05; do
    echo; echo "== Umbral 0,$u ($(cajas $u)/20 cajas)"
    $PY experimentos/comparar_dev.py empuje_v2_q$u E0_dev
  done
  echo; echo "Análisis de empujones:"
  $PY -I experimentos/analisis_empuje.py 2>/dev/null | sed -n '/umbral 0,02 (41-60)/,$p' || true
} > "$LOG" 2>&1
cp "$LOG" "$HOME/empuje_v2_resultado_final.txt"
echo "$(date '+%d-%m %H:%M') empuje v2 terminado; resumen en $LOG; apagando" >> resultados/logs/empuje_v2_progreso.log
sync; sleep 30
systemctl poweroff || sudo -n systemctl poweroff
