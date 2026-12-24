# 3D Bin Packing: mejorar IR-BPP

Repositorio de Sergio Codoceo (grupo G1, PUCV). Objetivo: subir la **utilización** (volumen de objetos / volumen del contenedor) de [IR-BPP](https://github.com/alexfrom0815/IR-BPP) (Zhao, Pan, Yu y Xu, 2023) al empacar **online** objetos irregulares, con física y viendo un solo objeto a la vez. Se parte de los modelos publicados por los autores, sin reentrenar desde cero.

El detalle de lo probado, lo descartado y el plan está en **[ESTADO.md](ESTADO.md)**.

## Resultados confirmados

100 cajas nuevas (101–200), física original, comparadas caja por caja. Diferencia en puntos de utilización ± error estándar.

| Conjunto | Método | IR-BPP | Con el método | Diferencia |
|---|---|---|---|---|
| BlockOut | Pesos aprendidos sin física: 13 medidas de la caja eligen el lugar, sin usar la red | 70,1 % | **72,4 %** | **+2,28 ± 0,53** |
| Kitchen | Asentar + reacomodo: si un objeto no cabe, se deja asentar la caja y, si no basta, se mueve uno ya puesto | 39,2 % (con rescate) | **40,8 %** | **+1,68 ± 0,31** |

- Son dos métodos distintos: todavía no hay uno que gane en todos los conjuntos. En BlockOut el reacomodo suma poco (+0,44 ± 0,16 en las cajas 61–100) y no pasa la regla de +1 punto; en General y ABC no se ha probado.
- El reacomodo es una **acción extra del robot** y se informa aparte de IR-BPP. Frente a solo dejar asentar la caja gana +1,35 ± 0,30.
- «Rescate»: antes de cerrar la caja, se busca lugar con una grilla de 1 cm y 32 giros.

## Contenido

| Ruta | Qué es |
|---|---|
| `IR-BPP/` | Código oficial, commit `0951c4c`, licencia MIT (`IR-BPP/LICENSE`). Solo se quitaron las imágenes del README |
| `evaluate_a5.py` | Evaluación principal: IR-BPP con o sin cada técnica, en las mismas cajas |
| `a5/` | Las técnicas. Las que funcionaron: `geometry.py` (pesos aprendidos), `rearrange.py` (asentar y reacomodar) y `rescue.py` (rescate) |
| `experimentos/` | Scripts para correr y comparar. `correr_tramos.sh` corre en paralelo y retoma lo que falte |
| `experimentos/geometria/` | Simulador sin física en C y aprendizaje de los pesos |
| `experimentos/visor/` | Visor 3D en vivo: página web y aplicación de escritorio |
| `resultados/geometria/` | Pesos y datos de BlockOut. El resto de `resultados/` no se sube |
| `tests/` | Pruebas. Salvo `test_restore.py`, la mayoría necesita Kitchen y su modelo |
| `research_notes/`, `reports/` | Notas de lectura e informe de técnicas |
| `CLAUDE.md` | Contexto completo del proyecto y convenciones |

## Instalación (Linux)

Hace falta conda y GCC. Para evaluar basta la CPU; la GPU solo se usó para seguir entrenando la red.

```bash
conda create -n irbpp python=3.7.7 -y
conda activate irbpp
pip install -r IR-BPP/requirements.txt
python tests/test_restore.py        # no necesita datos ni modelos
```

Si `rtree` falla al instalar en Arch o CachyOS: `sudo pacman -S spatialindex`.

Los datos y modelos no se suben; los enlaces de Google Drive están en `IR-BPP/README.md`:
- **Datos:** en `IR-BPP/dataset/<conjunto>/`, con `<conjunto>` = `kitchen`, `blockout`, `general` o `abc`.
- **Modelos:** en `IR-BPP/models/<conjunto>_online.pt`.

## Uso

Todo se corre desde la raíz del repositorio. Los scripts buscan Python en `~/miniconda3/envs/irbpp/bin/python`; para usar otro: `export PY=/ruta/a/python`.

```bash
# IR-BPP original en 20 cajas de Kitchen, dos a la vez
CUDA_VISIBLE_DEVICES= TRAMO=1 PARALELO=2 experimentos/correr_tramos.sh base 41 60 --k 1

# Las mismas cajas con rescate, asentar y reacomodo
CUDA_VISIBLE_DEVICES= TRAMO=1 PARALELO=2 experimentos/correr_tramos.sh metodo 41 60 \
    --k 1 --rescue 32 --rearrange 12 --asentar-primero

# Comparar caja por caja
python experimentos/comparar_dev.py metodo base
```

Los resultados quedan en `resultados/<nombre>/t*/episodios.csv` y `resumen.json`. Repetir el mismo comando retoma donde quedó y salta las cajas terminadas. Para BlockOut, agregar `DATOS=blockout GIROS=4`.

Los comandos exactos de las dos confirmaciones están en la sección 3 de [ESTADO.md](ESTADO.md).

| Opción de `evaluate_a5.py` | Qué hace |
|---|---|
| `--k 1` | IR-BPP decide como siempre |
| `--rescue 32` | Rescate con 32 giros |
| `--rearrange 12` | Mover un objeto ya puesto, con hasta 12 intentos. Requiere `--rescue` |
| `--asentar-primero` / `--solo-asentar` | Asentar antes de mover / solo asentar (control) |
| `--geo-weights` y `--geo-data` | Decidir con los pesos aprendidos |
| `--physics full` / `fast` / `none` | Física original / rápida / sin física. Las dos últimas, solo para explorar |

Las demás opciones, incluidas las de ideas descartadas, están descritas en `evaluate_a5.py`.

## Al comparar resultados

- **Usar muchas cajas:** la física es caótica y una caja puede variar varios puntos. Para ver una mejora de 1 punto hacen falta unas 100.
- **Usar el mismo `TRAMO`** en las dos corridas, porque cambia el azar de la red.
- **Confirmar con la física original:** en Kitchen, una mejora sin física desapareció al agregarla.
- **Cuidar la memoria:** el reacomodo llega a 3,6 GB por proceso en Kitchen; General y ABC usan cerca de 4 GB sin él.
- **No se miran objetos futuros:** el entorno genera el siguiente objeto real dentro de `step()`, pero estas técnicas no lo usan para ubicar el actual.
- El README de IR-BPP dice `--data_name`, pero el código lee `--dataset`.
