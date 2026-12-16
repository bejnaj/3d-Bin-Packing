#!/usr/bin/env bash
# Piloto del techo: una caja por proceso. Uso: techo_piloto.sh DESDE HASTA [K] [FUTUROS]
# Si se corta, relanzar igual: se salta las cajas terminadas.
cd "$(dirname "$0")/.."
export K=${3:-8} M=${4:-16} PY=${PY:-$HOME/miniconda3/envs/irbpp/bin/python}
export N=techo_piloto
mkdir -p resultados/logs/$N
una() {
  s=$(printf 's%04d' "$1")
  [ -f "resultados/$N/$s/resumen.json" ] && { echo "$s ya estaba"; return; }
  "$PY" experimentos/techo_piloto.py --k "$K" --rollouts "$M" --log-trials --episodes 1 --start-index "$1" \
    --name "$N/$s" --dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt --device 0 \
    --samplePointsNum 1024 --selectedAction 500 --resolutionA 0.02 --resolutionH 0.01 \
    > "resultados/logs/$N/$s.log" 2>&1 && echo "$(date +%H:%M) $s listo" || echo "$(date +%H:%M) $s FALLO"
}
export -f una
seq "$1" "$2" | xargs -P "${PROCS:-8}" -I{} bash -c 'una {}'
