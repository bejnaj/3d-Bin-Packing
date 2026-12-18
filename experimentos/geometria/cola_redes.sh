#!/bin/bash
# Juntar redes en General y ABC (sin fisica, cajas 6001-6064). Relanzar retoma (guarda caja por caja).
cd ~/3d-Bin-Packing
P=~/miniconda3/envs/irbpp/bin/python
F="PyBullet\|switched\|Warning\|_methods"
$P experimentos/geometria/barrido_promedio.py abc 6001 6064 4 k1+general@0.25 k1+kitchen@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_abc.log
$P experimentos/geometria/barrido_promedio.py general 6001 6064 2 k1+kitchen@0.25 k1+abc@0.25 2>&1 | grep --line-buffered -v "$F" > resultados/logs/redes_general.log
