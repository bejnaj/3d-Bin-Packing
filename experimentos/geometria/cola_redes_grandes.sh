#!/bin/bash
# ABC y General (mucha memoria): espera a que termine el ajuste B. Guarda caja por caja: relanzar retoma.
cd ~/3d-Bin-Packing
while systemctl --user is-active -q ajuste-b; do sleep 300; done
P=~/miniconda3/envs/irbpp/bin/python
B=experimentos/geometria/barrido_promedio.py
F="PyBullet\|switched\|Warning\|_methods"
$P $B abc 6001 6192 2 k1+general@0.25 k1+kitchen@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_abc.log
$P $B general 6001 6064 2 k1+kitchen@0.25 k1+abc@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_general.log
