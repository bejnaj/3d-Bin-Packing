#!/usr/bin/env bash
# Ajuste B v2 (idea #5 del 19-12). Relanzar este mismo archivo retoma donde quedo (tambien tras apagar el PC).
# Cambios frente al ajuste B: fisica rapida LCP_SI, 60 000 objetos (6x), red guardada cada 10 000 objetos.
# Reglas fijadas antes de ver resultados:
#   1) Seleccion: se elige la red con mejor utilizacion media SIN rescate en las cajas 41-60 (fisica rapida).
#   2) Confirmacion: esa red en las cajas 101-200 con fisica completa, contra IR-BPP corrido igual.
#      Pasa si sube al menos 1 punto sin rescate y la diferencia supera 2 errores estandar.
cd "$(dirname "$0")/.."; PY=$HOME/miniconda3/envs/irbpp/bin/python; R=resultados/ajuste_b2
exec 9> resultados/logs/ajuste_b2.lock; flock -n 9 || { echo "ya esta corriendo"; exit 1; }
exec >> resultados/logs/ajuste_b2_progreso.log 2>&1
echo "$(date '+%d-%m %H:%M') PARTE"
for intento in $(seq 20); do
  [ -s $R/resumen_ajuste.json ] && break
  $PY experimentos/ajustar_red.py --nombre ajuste_b2 --objetos 60000 --llenar 2000 --cada 1 --hito 10000 --fisica-rapida \
    --guardar-min 15 --dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt --resolutionA 0.02 --resolutionH 0.01 \
    >> resultados/logs/ajuste_b2.log 2>&1 9>&-
  c=$?; echo "$(date '+%d-%m %H:%M') ajuste termina con codigo $c (intento $intento)"
  [ $c = 143 ] && exit 143
  [ $c = 0 ] || sleep 60
done
[ -s $R/resumen_ajuste.json ] || { echo "ajuste FALLO"; tail -5 resultados/logs/ajuste_b2.log; exit 1; }
export CUDA_VISIBLE_DEVICES= TRAMO=1
# 1) Seleccion en 41-60 con fisica rapida
experimentos/correr_tramos.sh E0_rapida_41_60 41 60 --k 1 --rescue 32 --physics fast 9>&-
for red in $R/red_0[1-6]0000.pt; do
  n=$(basename $red .pt)
  MODELO=$red experimentos/correr_tramos.sh ajuste_b2_sel_${n#red_} 41 60 --k 1 --rescue 32 --physics fast 9>&-
done
MEJOR=$($PY - <<'EOF'
import csv, glob
def m(c):
    v = [float(r["util_sin_rescate"]) for f in glob.glob("resultados/%s/t*/episodios.csv" % c) for r in csv.DictReader(open(f))]
    return sum(v) / len(v) if len(v) == 20 else -1
sel = sorted(glob.glob("resultados/ajuste_b2_sel_*"))
for s in sel:
    print("%s %.2f" % (s, 100 * m(s.split("/", 1)[1])), file=open("resultados/ajuste_b2/seleccion.txt", "a"))
print(max(sel, key=lambda s: m(s.split("/", 1)[1])).rsplit("_", 1)[1])
EOF
)
echo "$(date '+%d-%m %H:%M') red elegida: $MEJOR (detalle en $R/seleccion.txt; IR-BPP rapida en E0_rapida_41_60)"
# 2) Confirmacion en 101-200 con fisica completa
MODELO=$R/red_$MEJOR.pt experimentos/correr_tramos.sh ajuste_b2_conf 101 200 --k 1 --rescue 32 9>&-
experimentos/correr_tramos.sh E0_101_200 101 200 --k 1 --rescue 32 9>&-
$PY experimentos/comparar_dev.py ajuste_b2_conf E0_101_200
echo "$(date '+%d-%m %H:%M') FIN"
