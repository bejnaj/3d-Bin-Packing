# Plan para ajustar la red de IR-BPP en Kitchen (16-12-2026)

Estado (17-12): etapa 0 hecha, A se salta, B en curso (`experimentos/ajuste_b.sh`; relanzarlo retoma). Cambia la decisión inicial de «no reentrenar» (CLAUDE.md, sección 1):
aquí se parte de la red preentrenada y se ajusta, no se entrena desde cero.

## Pregunta
¿Ajustar la red sube la utilización al menos 2 puntos sobre E0 (38,5 %), con un solo objeto a la vista?

## Qué se midió en este PC (experimentos/medir_entrenamiento.py)
| Medición | Valor |
|---|---|
| Colocar un objeto con los demás congelados (4 procesos) | 0,13 s; cerca de 640 000 al día |
| Colocar un objeto con física completa (4 procesos) | cerca de 3 s; cerca de 29 000 al día |
| Un paso de aprendizaje, lote de 64 | 0,14 s en GPU (0,46 GB); 1,35 s en CPU |
| IR-BPP en las cajas 41 a 60, física congelada | 39,0 %, frente a 41,6 % con física completa: -2,6 ± 1,0 puntos |

Los tiempos se midieron por separado. Al recolectar y aprender a la vez serán algo mayores.

**Aclaración del 17-12:** el paper (sección 3.4.2, «Partial Simulation») dice que para entrenar dejaron fijos los
objetos ya puestos, y que al evaluar siempre simulan todos. El comando del README no usa `--only-simulate-current`, por
lo que ese mismo día se anotó lo contrario por error; vale lo que dice el paper. Esto apoya el ajuste B: la red aprendería
por primera vez con los objetos moviéndose, igual que al evaluar. El ajuste A repetiría las condiciones originales.

## Razones para dudar
- La red ya está entrenada: seguir igual puede no cambiar nada.
- El piloto de simular hasta el final dio 0,00 ± 0,07 puntos por decisión. Con unas 30 decisiones por caja, ese
  margen no descarta +2 puntos, pero tampoco los sugiere.
- La tarjeta gráfica falló hoy a las 11:15 y sigue conectada con 2 de 16 líneas PCIe.

## Etapas
| Etapa | Qué se hace | Tiempo estimado | Se sigue solo si |
|---|---|---|---|
| 0. Preparar | Script propio de ajuste, con guardado cada 15 min y reanudación; tests | Cómputo: minutos | La red sin ajustar repite E0 exacto y una prueba de 2000 objetos no la empeora |
| 1. Ajuste A (control) | 100 000 objetos, física congelada | 5 a 7 h | Ver regla 1 |
| 2. Ajuste B (principal) | 10 000 objetos, física completa | 9 a 11 h | Ver regla 2 |
| 3. Confirmar | La mejor red y E0 en las cajas 1 a 200, física completa | Unas 10 h | Ver regla 3 |

A y B parten de la red original. B se corre aunque A no mejore, porque prueba otra causa.

## Configuración
- Tasa de aprendizaje 1e-5 (la original es 6,25e-5), para no borrar lo aprendido.
- Primero se llenan 5000 objetos de memoria (2000 en B) sin aprender.
- A: un paso de aprendizaje cada 4 objetos. B: un paso por objeto, porque hay pocos datos.
- Recompensa sin cambios: volumen colocado. Objetos al azar del generador de Kitchen; nunca las cajas de prueba.
- 4 procesos en CPU para la física y la GPU solo para aprender. Si la GPU falla, se reanuda desde el último guardado.

## Reglas fijadas antes de ver resultados
1. **Ajuste A:** en 200 cajas de desarrollo (1001 a 1200) con física congelada, unos 15 min por red. Se miran solo la
   red a mitad y al final. Pasa si sube al menos 1 punto y más de 2 errores estándar.
2. **Ajuste B:** en las cajas 41 a 100 con física completa, cerca de 1,5 h por red, más lo mismo una vez para E0. Pasa
   si sube al menos 1 punto. Es un filtro, no una prueba.
3. **Final:** cajas 1 a 40 y 101 a 200, que no se usaron para elegir. Es mejora si sube al menos 2 puntos y más de 2
   errores estándar (se espera un error de unos 0,5). Las 41 a 100 se informan aparte.
4. Si ni A ni B pasan, se deja de ajustar la red. No se prueban más tasas ni semillas hasta que alguna salga bien.
5. `--rescue 32` se suma al final y su aporte se informa aparte.

## Si no funciona
El paper puede apoyarse en lo ya medido: qué formas de mejorar la decisión no sirven en objetos irregulares con
física, por qué (diagnóstico A1) y cuánto ruido agrega la física a la evaluación.
