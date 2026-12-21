#!/usr/bin/env bash
# Corredor extra del empuje v2 (21-12): toma cajas libres de la 60 hacia la 41, en paralelo con empuje_v2_dev.sh.
# Al tomar una caja deja marcas (resumen.json y episodios.csv con solo la cabecera) para que el corredor
# original, que solo mira si esos archivos existen, la salte. Si la caja falla, borra las marcas.
# Uso: empuje_v2_extra.sh UMBRAL(02|05) PROCESOS     Relanzar retoma.
cd "$(dirname "$0")/.."; set -u
export U=$1 PY=$HOME/miniconda3/envs/irbpp/bin/python CUDA_VISIBLE_DEVICES= PUSH_VERBOSE=1
exec >> resultados/logs/empuje_v2_progreso.log 2>&1
caja() {
  s=$1; n=empuje_v2_q$U; t=$(printf 't%04d' "$s"); d=resultados/$n/$t; l=resultados/logs/$n/$t.log
  mkdir -p resultados/logs/$n resultados/$n
  [ -e "$l" ] && return 0                       # otro corredor ya la empezó o la terminó
  mkdir "$d" 2>/dev/null || return 0            # reclamo atómico
  : > "$l"
  echo "$(head -1 resultados/E0_dev/t0041/episodios.csv)" > "$d/episodios.csv"; echo '{"en_curso": true}' > "$d/resumen.json"
  echo "$(date +%H:%M) extra $n $t parte"
  if "$PY" evaluate_a5.py --k 1 --rescue 32 --push-speeds 3,10 --push-crit q --push-min-gain 0.$U --push-max-tilt 10 \
      --live resultados/live --episodes 1 --start-index "$s" --name "$n/$t" --dataset kitchen --resolutionRot 8 \
      --locmodel IR-BPP/models/kitchen_online.pt --device 0 --samplePointsNum 1024 --selectedAction 500 \
      --resolutionA 0.02 --resolutionH 0.01 > "$l" 2>&1 && [ "$(wc -l < "$d/episodios.csv")" -ge 2 ]; then
    echo "$(date +%H:%M) extra $n $t listo"
  else
    echo "$(date +%H:%M) extra $n $t FALLO"; rm -rf "$d"; mv "$l" "$l.fallo"; return 1
  fi
}
export -f caja
seq 60 -1 41 | xargs -P "$2" -I{} bash -c 'caja "$@"' _ {}
echo "$(date '+%d-%m %H:%M') extra q$U FIN"
