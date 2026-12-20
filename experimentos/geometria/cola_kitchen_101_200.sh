#!/bin/bash
# Kitchen con fisica, cajas 101-200, IR-BPP vs k1+general@0.25. Espera a que termine ajuste-b. Relanzar retoma.
cd ~/3d-Bin-Packing
while systemctl --user is-active --quiet ajuste-b; do sleep 60; done
F='PyBullet\|switched\|Warning\|_methods'
FISICA=1 ~/miniconda3/envs/irbpp/bin/python experimentos/geometria/barrido_promedio.py kitchen 101 200 3 k1+general@0.25 2>&1 | grep --line-buffered -v "$F" >> resultados/logs/redes_kitchen_fisica_101_200.log
