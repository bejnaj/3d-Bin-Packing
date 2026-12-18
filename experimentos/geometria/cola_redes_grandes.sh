#!/bin/bash
# ABC y General, 1 proceso cada uno (cabe junto al ajuste B con MemoryMax=5G). Guarda caja por caja: relanzar retoma.
cd ~/3d-Bin-Packing
P=~/miniconda3/envs/irbpp/bin/python
B=experimentos/geometria/barrido_promedio.py
F="PyBullet\|switched\|Warning\|_methods"
$P $B abc 6001 6192 1 k1+general@0.25 k1+kitchen@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_abc.log
$P $B general 6001 6064 1 k1+kitchen@0.25 k1+abc@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_general.log
