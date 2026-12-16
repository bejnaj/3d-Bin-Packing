#!/usr/bin/env bash
# Corre evaluate_a5.py por tramos de 5 secuencias, 4 en paralelo. Si se corta,
# volver a lanzarlo con los mismos argumentos: se salta los tramos terminados.
# Uso: correr_tramos.sh NOMBRE DESDE HASTA [opciones de evaluate_a5.py, p. ej. --k 5]
set -u
cd "$(dirname "$0")/.."
export NOMBRE=$1 HASTA=$3; DESDE=$2; shift 3
export PY=${PY:-$HOME/miniconda3/envs/irbpp/bin/python} TRAMO=5 SCRIPT=${SCRIPT:-evaluate_a5.py}
mkdir -p "resultados/logs/$NOMBRE"
tramo() {
  s=$1; shift
  n=$(( HASTA - s + 1 )); (( n > TRAMO )) && n=$TRAMO
  t=$(printf 't%04d' "$s")
  [ -f "resultados/$NOMBRE/$t/resumen.json" ] && { echo "$t ya estaba"; return 0; }
  "$PY" "$SCRIPT" "$@" --episodes "$n" --start-index "$s" --name "$NOMBRE/$t" \
    --dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt --device 0 \
    --samplePointsNum 1024 --selectedAction 500 --resolutionA 0.02 --resolutionH 0.01 \
    > "resultados/logs/$NOMBRE/$t.log" 2>&1 \
    && echo "$(date +%H:%M) $t listo" || { echo "$(date +%H:%M) $t FALLO"; return 1; }
}
export -f tramo
seq "$DESDE" $TRAMO "$HASTA" | xargs -P 4 -I{} bash -c 'tramo "$@"' _ {} "$@"
