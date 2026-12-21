#!/usr/bin/env bash
# Vigilante de experimentos (21-12). Lo corre el timer de usuario `vigilar` cada 5 minutos.
# Lee resultados/logs/vigilar_unidades.txt: una línea por unidad: UNIDAD|patrón de archivos de avance|minutos máx. sin cambios
# Avisa (notificación + resultados/logs/vigilancia.log) si: la unidad no está activa, sus archivos de avance no cambian
# hace más de N minutos, systemd-oomd mató algo, o la memoria disponible baja de 1,5 GB. No relanza nada solo.
cd "$(dirname "$0")/.."
LISTA=resultados/logs/vigilar_unidades.txt; LOG=resultados/logs/vigilancia.log; EST=resultados/logs/.vigilancia_avisos
touch "$EST"; ahora=$(date +%s); problemas=()
avisar() {  # repite el mismo aviso como máximo cada 30 min
  local clave=$1 msg=$2 ult
  ult=$(grep -F "$clave|" "$EST" | tail -1 | cut -d'|' -f2)
  echo "$(date '+%d-%m %H:%M') PROBLEMA $msg" >> "$LOG"
  if [ -z "$ult" ] || (( ahora - ult > 1800 )); then
    notify-send -u critical -a "Experimentos IR-BPP" "Experimento con problemas" "$msg" 2>/dev/null
    echo "$clave|$ahora" >> "$EST"
  fi
  problemas+=("$msg")
}
[ -s "$LISTA" ] || exit 0
while IFS='|' read -r u patron maxmin; do
  [ -z "$u" ] || [ "${u:0:1}" = "#" ] && continue
  estado=$(systemctl --user is-active "$u" 2>/dev/null)
  if [ "$estado" != active ]; then
    res=$(systemctl --user show "$u" -p Result --value 2>/dev/null)
    avisar "$u-muerta" "$u no está corriendo (estado: ${estado:-desconocido}, resultado: ${res:-?})"
    continue
  fi
  ult=$(ls -t $patron 2>/dev/null | head -1)
  if [ -n "$ult" ]; then
    edad=$(( (ahora - $(stat -c %Y "$ult")) / 60 ))
    (( edad > maxmin )) && avisar "$u-quieta" "$u sin avance hace $edad min (último archivo: $(basename "$ult"))"
  else
    inicio=$(systemctl --user show "$u" -p ActiveEnterTimestamp --value 2>/dev/null)
    viva=$(( (ahora - $(date -d "$inicio" +%s 2>/dev/null || echo "$ahora")) / 60 ))
    (( viva > maxmin )) && avisar "$u-sinarchivo" "$u: sin archivos de avance tras $viva min ($patron)"
  fi
done < "$LISTA"
# Link público del túnel: si cambió (reinicio del túnel), guardarlo y avisar.
if systemctl --user is-active -q visor-tunel 2>/dev/null; then
  t0=$(systemctl --user show visor-tunel -p ActiveEnterTimestamp --value)
  link=$(journalctl --user -u visor-tunel --since "$t0" --no-pager 2>/dev/null | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1)
  if [ -n "$link" ] && [ "$link" != "$(cat resultados/live/link_publico.txt 2>/dev/null)" ]; then
    echo "$link" > resultados/live/link_publico.txt
    echo "$(date '+%d-%m %H:%M') link público nuevo: $link" >> "$LOG"
    notify-send -a "Experimentos IR-BPP" "Visor: link público nuevo" "$link" 2>/dev/null
  fi
fi
oom=$(journalctl --user --since "-6min" --no-pager 2>/dev/null | grep -E "oom-kill|systemd-oomd killed" | head -1)
[ -n "$oom" ] && avisar "oom-$(echo "$oom" | md5sum | cut -c1-8)" "systemd-oomd mató procesos: ${oom##*: }"
disp=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
(( disp < 1536 )) && avisar "memoria" "memoria disponible baja: ${disp} MB"
[ ${#problemas[@]} -eq 0 ] && echo "$(date '+%d-%m %H:%M') ok ($(grep -cv '^#' "$LISTA") unidades, ${disp} MB libres)" >> "$LOG"
exit 0
