#!/bin/bash
# Juntar redes en Kitchen mientras corre el ajuste B (poca memoria). Guarda caja por caja: relanzar retoma.
cd ~/3d-Bin-Packing
P=~/miniconda3/envs/irbpp/bin/python
B=experimentos/geometria/barrido_promedio.py
F="PyBullet\|switched\|Warning\|_methods"
# 1. Pesos cercanos a 0,25, sin fisica, 192 cajas
$P $B kitchen 6001 6228 2 k1+general@0.25 k1+general@0.15 k1+general@0.35 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_kitchen3.log
# 2. Con fisica original, cajas 41-100 (sin rescate)
FISICA=1 $P $B kitchen 41 100 2 k1+general@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_kitchen_fisica.log
