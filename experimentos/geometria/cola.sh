#!/usr/bin/env bash
# Sin fisica: aprender los pesos en BlockOut y Kitchen y correr IR-BPP igual (sin fisica) en las cajas 1001-1060.
# Los pesos se prueban en 1001-3000; se aprenden con objetos al azar, nunca con las secuencias.
cd "$(dirname "$0")/../.."; R=resultados/geometria; exec >> $R/progreso.log 2>&1; export CUDA_VISIBLE_DEVICES= PARALELO=1
for d in blockout kitchen; do
  [ -s $R/cem_$d.fin ] || { experimentos/geometria/motor $R/$d.bin aprender 20 60 2 1 > $R/cem_$d.txt && mv $R/cem_$d.txt $R/cem_$d.fin; }
  echo "== $d"; tail -n 1 $R/cem_$d.fin; experimentos/geometria/motor $R/$d.bin probar 1001 1060 2 $(grep PESOS $R/cem_$d.fin | tail -n 1 | cut -d' ' -f2-)
  g=8; [ $d = blockout ] && g=4
  DATOS=$d GIROS=$g experimentos/correr_tramos.sh sinfisica_$d 1001 1060 --k 1 --physics none > /dev/null
  cat resultados/sinfisica_$d/t*/episodios.csv | awk -F, '$1+0>0{n++;s+=$2;q+=$2*$2}END{m=s/n;printf "IR-BPP sin fisica %d cajas: %.2f +- %.2f\n",n,100*m,100*sqrt((q/n-m*m)/(n-1))}'
done
echo FIN
