# Estado del proyecto: mejorar IR-BPP

**24-12-2026 · Sergio Codoceo (G1, PUCV).** Meta: subir la utilización de IR-BPP en empaque online de objetos irregulares, con física, un solo objeto a la vista y un método que sirva para los 4 conjuntos de datos.

**En una línea:** hay dos mejoras confirmadas con física original, una en BlockOut y otra en Kitchen, pero son métodos distintos. Todavía no hay un método único para todos los conjuntos.

*Cómo leer los números: diferencia media en puntos de utilización ± error estándar (EE), caja por caja contra IR-BPP en las mismas cajas. Regla usual, fijada antes de ver resultados: al menos +1 punto y más de 2 EE. Se explora en las cajas 41–100 y se confirma en las 101–200.*

## 1. Lo que funcionó

| Método (100 cajas nuevas, 101–200) | IR-BPP | Con el método | Diferencia | Mejor / peor / igual |
|---|---|---|---|---|
| **BlockOut: pesos aprendidos sin física.** 13 medidas de la caja eligen el lugar, sin usar la red | 70,1 % | **72,4 %** | **+2,28 ± 0,53** | 50 / 22 / 28 |
| **Kitchen: asentar + reacomodo.** Si un objeto no cabe, se deja asentar la caja; si no basta, se mueve uno ya puesto | 39,2 % (con rescate) | **40,8 %** | **+1,68 ± 0,31** | 35 / 0 / 65 |
| Lo mismo, contra el control de solo asentar | 39,5 % (control) | 40,8 % | **+1,35 ± 0,30** | 27 / 0 / 73 |

- **Rescate al final** (buscar lugar con grilla de 1 cm y 32 giros antes de cerrar): +0,33 puntos en Kitchen, agregó objetos en 10 de 100 cajas. Se conserva siempre y se informa aparte.
- **Base reproducida:** Kitchen 38,8 % sin rescate (paper: 39,2 %); BlockOut 70,1 % (paper: 71,0 %). General y ABC no se han corrido completos con física.

**Límites que hay que declarar**
- El reacomodo es una **acción extra del robot**, así que se informa aparte de IR-BPP. Que ninguna caja empeore frente a IR-BPP con rescate es por diseño: solo actúa cuando la caja se iba a cerrar.
- Se acepta la misma simulación que se probó; un robot tendría que repetir el movimiento y podría salir distinto. Tiene hasta 12 intentos y el control uno (23 de los 31 objetos entraron al primero).
- Los pesos aprendidos no se trasladan: sin física empatan en General (+0,19 ± 0,73) y ABC (+0,41 ± 0,49), y pierden en Kitchen (35,2 % contra 36,5 %).

## 2. Lo que no funcionó (Kitchen, salvo que se indique)

| Idea | Resultado |
|---|---|
| Probar antes de soltar (simular los 3 o 5 mejores lugares) | −0,4 a −1,3; eligiendo candidatos sin la red, −7,5 ± 1,1 |
| Simular hasta el final con objetos al azar | 0,00 ± 0,07 por decisión (piloto de 60 decisiones) |
| Restar huecos tapados / promediar la red en 4 giros | −1,5 ± 0,9 / −2,3 ± 1,0 |
| Grilla de 1 cm / ajuste fino de la pose | +0,0 ± 0,5 / −0,3 ± 1,2 |
| Elegir la cara de apoyo / corregir nubes de puntos | −1,0 a −1,3 (± 0,7) / −0,4 ± 1,1 |
| Red + 13 medidas, cavidades, caso pesimista u optimista (sin física) | Ninguna mejora clara; la mejor, +0,26 ± 0,4 |
| Juntar la red con la de General | Sin física +0,66 ± 0,29; **con física −0,07 ± 0,38** (160 cajas) |
| Seguir entrenando la red: 10 000 / 60 000 objetos | −0,58 ± 0,72 / −0,01 ± 0,53 |
| Campo de distancias (SDF-Pack), física rápida | Solo: −4,8 Kitchen, −9,0 BlockOut; con la red, a lo más +1,0 ± 1,2 |
| Empujar tras colocar, v1 / v2 | −13,0 ± 5,1 (4 cajas) / +0,43 ± 0,71 (20 cajas; v3 en pausa) |

**Lo aprendido**
- En Kitchen, lo que gana sin física puede desaparecer con física: validar siempre con la original.
- La física es caótica: mover 1 mm el primer objeto cambió una caja hasta 19,8 puntos. Una caja suelta no prueba nada; para ver +1 punto hacen falta unas 100.
- La caja se cierra cuando llega un objeto que ya no cabe. El reacomodo ataca justo eso.

## 3. Cómo reproducirlo

**Preparar** (Python 3.7.7, GCC; datos y modelos: enlaces en `IR-BPP/README.md`, van en `IR-BPP/dataset/<conjunto>/` e `IR-BPP/models/<conjunto>_online.pt`):
```bash
conda create -n irbpp python=3.7.7 -y && conda activate irbpp
pip install -r IR-BPP/requirements.txt && python tests/test_restore.py
```

**Kitchen** (código en `5cc794a`; cerca de 10 h con 2 procesos, hasta 3,6 GB cada uno). Desde la raíz del repositorio:
```bash
CUDA_VISIBLE_DEVICES= TRAMO=1 PARALELO=2 experimentos/correr_tramos.sh E0_101_200 101 200 --k 1 --rescue 32
experimentos/reacomodo_confirmar.sh      # método y control
python3 experimentos/reacomodo/comparar_confirmacion.py
```

**BlockOut** (código en `a9177e3` y `54f6af3`):
```bash
cd experimentos/geometria && gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC motor.c -o motor.so -lm && cd ../..
experimentos/confirmar_blockout.sh       # corre y compara; log: resultados/logs/confirmar_blockout.log
```

- Todo guarda caja por caja: repetir el mismo comando retoma donde quedó y **salta lo ya terminado**. Para repetir de cero, usar otro nombre de corrida.
- Comparar solo corridas con el mismo `TRAMO`, porque cambia el azar de la red.
- **Falta en GitHub:** `resultados/` no se sube. Ahí están los CSV y también los pesos y datos de BlockOut (`resultados/geometria/cem_blockout.fin` y `blockout.bin`); sin ellos, la parte de BlockOut no corre en otro PC.
- **Comprobado el 24-12:** las diferencias de la tabla 1 se recalcularon desde los CSV y coinciden. Además se repitió la caja 101 de BlockOut con el código actual y dio idéntica (77,67 %).

## 4. Plan

1. **Dejar el resultado reproducible.** Subir los pesos y datos de BlockOut y el `CLAUDE.md` al día (el de GitHub aún dice que la confirmación está en curso), y corregir el `README.md`, que quedó en el 10–17 de diciembre.
2. **Reacomodo en BlockOut.** Primero 41–60 con su control y una referencia nueva con rescate; si cumple la regla, 101–200. Probar también si se suma a los pesos aprendidos (hoy, al reacomodar, el objeto nuevo lo ubica la red y no los pesos).
3. **Reacomodo en General y ABC.** Medir antes la memoria con un solo proceso (General ya se cayó por eso). Mismo método, control y regla, sin ajustes por conjunto.
4. **Decidir según 2 y 3.** Si gana en los cuatro, ese es el método general. Si no, elegir entre mover dos objetos (sin física, posible +2,8 contra +1,9 con uno) o presentar un método por tipo de objeto.
5. **Evaluación final y paper.** Congelar el método, correr la evaluación final y actualizar la guía del curso y el borrador, que tiene referencias por verificar.

## 5. Por definir (Sergio)

- Fecha de entrega del paper o del curso: no aparece en ninguna fuente revisada.
- Tamaño de la evaluación final: el plan original (E6) dice 2000 cajas por conjunto. Al ritmo medido en Kitchen, solo el método tomaría unos 5 días (estimado).
- Si una acción extra del robot cuenta como mejora de IR-BPP. Sigue como pregunta abierta en el Google Doc.

*Fuentes: `CLAUDE.md` y su historial, commits hasta `42d94a3`, Google Doc «G1 – Combinatoria» (Resumen, Bitácora y Experimentos · integrante 2), sesiones de Claude del 11 al 23-12 y los CSV de `resultados/`.*
