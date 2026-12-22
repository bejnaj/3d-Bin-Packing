#!/usr/bin/env bash
# Corre evaluate_a5.py por tramos de 5 secuencias, 4 en paralelo. Si se corta,
# volver a lanzarlo con los mismos argumentos: se salta los tramos terminados.
# Uso: correr_tramos.sh NOMBRE DESDE HASTA [opciones de evaluate_a5.py, p. ej. --k 5]
# Otra red: MODELO=resultados/x/red_010000.pt correr_tramos.sh ...
# Guardar caja por caja: TRAMO=1 (comparar solo con corridas del mismo TRAMO: cambia el azar de la red).
# Visor 3D: uno de los procesos paralelos escribe resultados/live (no cambia los resultados). LIVE=0 lo apaga.
set -u
cd "$(dirname "$0")/.."
export NOMBRE=$1 HASTA=$3; DESDE=$2; shift 3
export PY=${PY:-$HOME/miniconda3/envs/irbpp/bin/python} TRAMO=${TRAMO:-5} SCRIPT=${SCRIPT:-evaluate_a5.py}
export DATOS=${DATOS:-kitchen} GIROS=${GIROS:-8}  # BlockOut: DATOS=blockout GIROS=4
export LIVE=${LIVE:-1}
export MODELO=${MODELO:-IR-BPP/models/${DATOS}_online.pt}
mkdir -p "resultados/logs/$NOMBRE"
tramo() {
  s=$1; shift
  n=$(( HASTA - s + 1 )); (( n > TRAMO )) && n=$TRAMO
  t=$(printf 't%04d' "$s")
  # -s: un corte de luz puede dejar archivos vacios; esos se repiten.
  [ -s "resultados/$NOMBRE/$t/resumen.json" ] && [ -s "resultados/$NOMBRE/$t/episodios.csv" ] && { echo "$t ya estaba"; return 0; }
  # Solo el primer proceso, y no si ya se paso --live a mano.
  [ "$LIVE" = 1 ] && [ "${CUPO:-1}" = 0 ] && [ "$SCRIPT" = evaluate_a5.py ] && [[ " $* " != *" --live "* ]] && set -- "$@" --live resultados/live
  "$PY" "$SCRIPT" "$@" --episodes "$n" --start-index "$s" --name "$NOMBRE/$t" \
    --dataset "$DATOS" --resolutionRot "$GIROS" --locmodel "$MODELO" --device 0 \
    --samplePointsNum 1024 --selectedAction 500 --resolutionA 0.02 --resolutionH 0.01 \
    > "resultados/logs/$NOMBRE/$t.log" 2>&1 \
    && echo "$(date +%H:%M) $t listo" || { echo "$(date +%H:%M) $t FALLO"; return 1; }
}
export -f tramo
seq "$DESDE" $TRAMO "$HASTA" | xargs --process-slot-var=CUPO -P "${PARALELO:-4}" -I{} bash -c 'tramo "$@"' _ {} "$@"
