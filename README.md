# 3D Bin Packing: mejorar IR-BPP sin reentrenar

Repositorio de Sergio Codoceo (grupo G1, PUCV). Objetivo: subir la **utilización** de IR-BPP en el caso online, manteniendo menos de 1 s por objeto, **sin reentrenar** la política publicada.

## Contenido

| Ruta | Qué es |
|---|---|
| `IR-BPP/` | Copia del código oficial de IR-BPP (Zhao, Pan, Yu y Xu, 2023), sin cambios. Origen: https://github.com/alexfrom0815/IR-BPP, commit `0951c4c` (21-01-2026). Licencia MIT en `IR-BPP/LICENSE`. Se quitaron solo las imágenes del README. |
| `a5/lookahead.py` | Idea A5, «probar antes de soltar»: simula los K mejores candidatos, puntúa el contenedor resultante y ejecuta el mejor. |
| `evaluate_a5.py` | Evalúa IR-BPP con y sin A5 en las mismas secuencias de prueba y guarda los resultados. |
| `tests/test_restore.py` | Prueba que guardar y restaurar el estado de PyBullet deja todo igual. No necesita datasets. |
| `experimentos/protocolo.md` | Qué se compara, con qué datos y cuándo se considera que funcionó. |

## Instalación (CachyOS / Linux)

```bash
nvidia-smi                      # debe mostrar la GPU
conda create -n irbpp python==3.7.7
conda activate irbpp
pip install -r IR-BPP/requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # True
```

Si `rtree` falla al instalar: `sudo pacman -S spatialindex`.

Datos y modelos (no se suben a git):
- Datasets: enlace de Google Drive en `IR-BPP/README.md`. Descomprimir en `IR-BPP/dataset/<nombre>/` (con `shape_vhacd`, `pointCloud`, `id2shape.pt`, `test_sequence.pt`).
- Modelos preentrenados: enlace de Google Drive en `IR-BPP/README.md`. Guardarlos, por ejemplo, en `IR-BPP/models/`.

## Uso

Primero, la prueba de guardar/restaurar:

```bash
python tests/test_restore.py
```

Luego, desde la raíz del repositorio (los argumentos de IR-BPP se pasan igual que en su `main.py`):

```bash
# 1. IR-BPP original en 20 secuencias (comprobar que todo corre y medir tiempo)
python evaluate_a5.py --k 1 --episodes 20 --dataset kitchen \
    --locmodel IR-BPP/models/<modelo_kitchen>.pt --device 0 \
    --samplePointsNum 1024 --selectedAction 500 --resolutionA 0.02 --resolutionH 0.01

# 2. Sanidad: k=1 simulando y restaurando; debe dar la misma utilización que el paso 1
python evaluate_a5.py --k 1 --force-trial --episodes 20 --dataset kitchen --locmodel ...

# 3. A5 con 5 candidatos y la regla del mapa de alturas
python evaluate_a5.py --k 5 --value heightmap --episodes 200 --dataset kitchen --locmodel ...
```

Opciones de A5:

| Opción | Valores | Qué hace |
|---|---|---|
| `--k` | 1, 3, 5, 10… | Candidatos que se prueban (1 = IR-BPP original) |
| `--rank` | `q`, `height` | Elegir los K por el Q de la red, o por altura (baseline simple tipo HM) |
| `--value` | `none`, `heightmap`, `q` | Puntaje del contenedor: solo recompensa; regla de altura y rugosidad; o promedio del mejor Q con objetos al azar |
| `--beta` | número | Peso de la rugosidad en `heightmap` |
| `--samples` | número | Objetos al azar para `--value q` |
| `--force-trial` | — | Simula aunque k=1 (prueba de sanidad) |
| `--episodes`, `--start-index` | números | Cuántas secuencias y desde cuál (1 = la misma con la que parte `test()` de IR-BPP) |

Resultados: `resultados/<nombre>/episodios.csv` y `resumen.json` (utilización media, error estándar, segundos por decisión).

## Notas importantes

- **Error conocido del código original:** `binPhy.py` lee `args['only_simulate_current']`, que `arguments.py` no define. Ejecutando `IR-BPP/main.py` directamente probablemente aparece `KeyError: 'only_simulate_current'`. `evaluate_a5.py` lo resuelve fijando `only_simulate_current = False` (evaluación con simulación global, como en el paper). Para correr `main.py` hay que agregar ese argumento.
- **El README de IR-BPP dice `--data_name`, pero el código lee `--dataset`.** Usar `--dataset`.
- **A5 no mira objetos futuros:** el entorno genera el siguiente objeto real dentro de `step()`, pero el puntaje nunca lo usa. La comparación con IR-BPP online es justa.
- **Estado:** `a5/lookahead.py` y `evaluate_a5.py` todavía no se han ejecutado con IR-BPP real (faltaban los datasets). La lógica de guardar/restaurar se probó con un simulador falso; `tests/test_restore.py` la prueba con PyBullet real.
