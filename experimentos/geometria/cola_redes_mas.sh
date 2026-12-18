#!/bin/bash
# Mas cajas para General y ABC, y BlockOut; sin fisica, 1 proceso. Guarda caja por caja: relanzar retoma.
cd ~/3d-Bin-Packing
P=~/miniconda3/envs/irbpp/bin/python
B=experimentos/geometria/barrido_promedio.py
F="PyBullet\|switched\|Warning\|_methods"
$P $B general 6001 6256 1 k1+kitchen@0.25 k1+abc@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_general2.log
$P $B blockout 6001 6192 1 k1+general@0.25 k1+kitchen@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_blockout.log
$P $B abc 6001 6448 1 k1+general@0.25 k1+kitchen@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_abc2.log
