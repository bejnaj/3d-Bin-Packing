# Contexto del proyecto para Claude Code

Resumen del proyecto al 24-12-2026. Léelo antes de trabajar en este repositorio. El detalle día a día está en la bitácora del Google Doc (sección 11).

## 1. Usuario y forma de trabajar

- **Usuario:** Sergio Codoceo, estudiante PUCV, grupo G1 («integrante 2» en el documento del grupo). Solo él trabaja en este repositorio; el resto del grupo usa otros repositorios.
- **Idioma:** español (Chile), también en las respuestas. Explicaciones simples y concretas, sin tecnicismos innecesarios. Si algo es una estimación y no un dato medido, decirlo.
- **Equipo:** Intel Core i3 de 10.ª generación (4 núcleos / 8 hilos), 16 GB de RAM, NVIDIA GTX 1660 (6 GB, enlace PCIe ×2 inestable: la física corre en CPU), **CachyOS** (Arch). Todo el proyecto está en el SSD de 480 GB (`/home`); el disco de 1 TB (`/mnt/datos`) es mecánico y no se usa.
- **El PC se usa solo para experimentos:** usar todos los recursos, corriendo en paralelo todo lo que no cambie los resultados. Los experimentos pueden durar horas; correrlos completos, sin recortar.
- **Prioridad:** subir la utilización. Desde el 16-12 el límite de 1 s por objeto no importa por ahora.
- **Reglas fijas:** un solo objeto a la vista (sin buffer). Conservar el rescate al final (`--rescue 32`) y reportar su aporte aparte. Las acciones extra del robot (empujar, reacomodar) se reportan aparte de IR-BPP.

## 2. Objetivo

Mejorar **IR-BPP** (Zhao, Pan, Yu y Xu, 2023, *Learning Physically Realizable Skills for Online Packing of General 3D Shapes*, ACM TOG, arXiv 2212.02094) en 3D Bin Packing **online** con objetos irregulares y física, y escribir un paper. Se busca un método que sirva para **todos** los datasets, no solo para uno.

- **Métrica:** utilización (volumen de objetos / volumen del contenedor).
- **Cómputo:** no se reentrena IR-BPP desde cero (≈48 h con 16 procesos en el paper). Sí se permite seguir entrenando los modelos de los autores (ajuste fino).

## 3. IR-BPP en datos (del paper)

| Aspecto | Valor |
|---|---|
| Contenedor | 32 × 32 × 30 cm, mapa de alturas de 1 cm |
| Objeto | Nube de 1024 puntos |
| Rotaciones | Solo eje vertical, pasos de π/4 (8) |
| Candidatos | Vértices convexos de regiones factibles, grilla de 2 cm; tope 500 (se observan hasta 868). Si sobran, el código conserva los 500 más bajos (`binPhy.py`, ~línea 211) |
| Algoritmo | Rainbow DQN, simulación PyBullet hasta el reposo |
| Utilización online | General 44,5 % · BlockOut 71,0 % · Kitchen 39,2 % · ABC 34,0 % |
| Con buffer de 10 | General 55,7 % · BlockOut 78,0 % · Kitchen 57,8 % |
| Mejor heurística | MTPE 37,3 % (General) · BLBF 61,9 % (BlockOut) · HM 32,6 % (Kitchen) |
| Tiempo de decisión | 0,02 a 0,04 s por objeto |
| Evaluación estándar | 2000 secuencias por dataset (`test_sequence.pt`) |

## 4. Contenido del repositorio

| Ruta | Qué es |
|---|---|
| `IR-BPP/` | Código oficial (https://github.com/alexfrom0815/IR-BPP, commit `0951c4c`, licencia MIT), sin cambios salvo quitar imágenes del README. Datasets en `IR-BPP/dataset/{kitchen,blockout,general,abc}` y modelos en `IR-BPP/models/<dataset>_online.pt` (no van al repositorio) |
| `evaluate_a5.py` | Evaluación principal: IR-BPP con o sin cada técnica, en las mismas cajas. Guarda `resultados/<nombre>/episodios.csv` y `resumen.json`. Reinicia PyBullet en cada caja (`--keep-physics` conserva el comportamiento viejo) |
| `a5/` | Técnicas: `lookahead.py` («probar antes de soltar» y guardar/restaurar estado), `rollout.py`, `rescue.py`, `refine.py`, `fine_candidates.py`, `faces.py`, `clouds.py`, `geometry.py` y `geoq.py` (pesos aprendidos), `local_physics.py`, `sdf.py` (TSDF tipo SDF-Pack), `push.py` (empuje), `rearrange.py` (reacomodo con física y su control de solo asentar) |
| `experimentos/correr_tramos.sh` | Corre `evaluate_a5.py` por tramos en paralelo y retoma lo que falte |
| `experimentos/comparar_dev.py` | Compara dos corridas caja por caja (media, error estándar, mejores/peores) |
| `experimentos/geometria/` | Simulador sin física en C (`motor.c`), aprendizaje de pesos, barridos sin física o con física rápida (`aprender_q.py`, `barrido_*.py`) |
| `experimentos/reacomodo/` | Medición del reacomodo sin física: `techo.py` (usa los `cierre_*.pkl` de `--log-cierre`) y `encaje.c` (compilar con `gcc -O3 -march=native -shared -fPIC -o encaje.so encaje.c -lm`). Comparaciones caja por caja: `comparar_control.py` (61–100) y `comparar_confirmacion.py` (101–200) |
| `experimentos/ajustar_red.py`, `ajuste_b*.sh` | Ajuste fino de la red de IR-BPP con física |
| `experimentos/cola_*.sh` | Colas de experimentos para lanzar con systemd (sección 6) |
| `tests/` | Pruebas: guardar/restaurar, rescate, grilla fina, caras, nubes, ajuste, rollouts |
| `research_notes/`, `reports/` | Notas de lectura e informes de investigación (sin commit) |

### Archivos clave de IR-BPP
- `IR-BPP/tools.py` → `test()`: bucle de evaluación (`dqn.act(state, mask)` + `env.step(action)`); `get_mask_from_state`, `registration_envs`.
- `IR-BPP/agent.py` → `act()`: valores Q distribucionales (`(online_net(state) * support).sum(2)`) y argmax.
- `IR-BPP/environment/physics0/binPhy.py` → `PackingGame`: `reset(index)`, `cur_observation()` (genera candidatos y **el siguiente objeto real**), `step()` (coloca, simula, actualiza mapa de alturas, avanza la cola).
- `IR-BPP/environment/physics0/Interface.py` → wrapper PyBullet. El mundo está escalado ×100 y la gravedad es −10.
- `IR-BPP/environment/physics0/space.py` → `Space`: `heightmapC`, `shot_whole()`, `get_possible_position()`.
- En evaluación `globalView = True`: los objetos ya colocados siguen dinámicos y pueden moverse.
- En `kitchen/id2shape.pt` cada id es un objeto en una pose estable.

### Errores conocidos del código original
- `elementWise` no está declarado en `arguments.py`, pero solo se lee si no hay `--selectedAction`.
- `only_simulate_current` está declarado (`--only-simulate-current`, apagado por defecto). El paper entrena con los objetos ya puestos fijos y evalúa con todos moviéndose.
- El README de IR-BPP dice `--data_name`, pero el código lee `--dataset`.

## 5. Cómo se evalúa (convenciones)

- **Comando base** (Kitchen, como E0):
  ```bash
  CUDA_VISIBLE_DEVICES= TRAMO=1 experimentos/correr_tramos.sh NOMBRE 41 60 --k 1 --rescue 32
  # otros datos: DATOS=blockout GIROS=4 ... ; otra red: MODELO=ruta.pt ...
  ```
- **Cajas:** desarrollo en las **41–60** (o 41–100); confirmación en cajas nuevas, **101–200**. Las cajas ≥ 1001 o ≥ 5001 se usan para aprender pesos sin física y nunca para evaluar.
- **Regla de éxito, fijada antes de ver resultados:** mejora de al menos **+1 punto** y más de **2 errores estándar**, caja por caja frente a IR-BPP en las mismas cajas. Lo que gana en desarrollo se confirma en 101–200.
- **Referencias guardadas:** `E0_101_200` (IR-BPP con rescate, física completa, 101–200, `TRAMO=1`: 38,82 ± 0,71 sin rescate y 39,15 ± 0,71 con rescate). También hay IR-BPP con física en 41–200 en `resultados/geometria/promedio_kitchen_fisica.json` (`k1`). Revisar ambas antes de repetir una referencia. `E0_dev` (IR-BPP con rescate, física completa, cajas 41–100, `TRAMO=1`). Comparar solo corridas con el mismo `TRAMO`, porque cambia el azar de la red.
- **Ruido:** la física es caótica; una caja puede variar varios puntos. Para ver +1 punto hacen falta unas 100 cajas.
- **Física:** `--physics full` (original) para resultados finales; `--physics fast` (LCP_SI, ~9× más rápida en Kitchen, +0,1 ± 0,9 puntos frente a la original) para explorar; `none` sin física. **En Kitchen, lo que gana sin física no se traslada a la física (ver sección 7): validar siempre con física.**
- **Comparar:** `python experimentos/comparar_dev.py NOMBRE E0_dev`.

## 6. Cómo se corren los experimentos largos

- Con systemd de usuario, para que sobrevivan al cierre de la terminal:
  `systemd-run --user --unit=NOMBRE --collect [-p MemoryMax=5G] ~/3d-Bin-Packing/experimentos/cola_X.sh`.
  Todas las colas guardan caja por caja: relanzarlas retoma donde quedaron (también tras apagar el PC).
- **No matar el PID principal de una unidad:** systemd detiene toda la unidad y se pierden las cajas a medias. Detener con `systemctl --user stop NOMBRE`.
- **Vigilancia:** `experimentos/vigilar.sh` corre cada 5 min (timer `vigilar`) y avisa con notificación si una unidad de `resultados/logs/vigilar_unidades.txt` se cae, deja de avanzar o falta memoria; registro en `resultados/logs/vigilancia.log`. Al lanzar una tarea, agregarla a esa lista; al terminar, quitarla. **Antes de informar un avance, comprobar que el proceso siga vivo** (el 21-12 el TSDF murió por OOM y se informó como si siguiera).
- **Visor en vivo:** desde el 22-12 `correr_tramos.sh` lo activa solo en uno de los procesos (`LIVE=0` lo apaga); no cambia los resultados (3 cajas idénticas). `--live resultados/live` en `evaluate_a5.py` escribe un JSON por paso (poses, candidatos con nota Q, empujones probados) y exporta las mallas una vez (`a5/live.py`). `experimentos/visor/servidor.py` (servicio de usuario `visor-web`, puerto 8765) sirve la página web (`experimentos/visor/web/index.html`, three.js) y `/api/avance` (lee `experimentos/visor/tareas.json`: al lanzar una tarea, agregarla ahí). En la casa: http://192.168.1.87:8765 (ufw abierto solo a 192.168.1.0/24). Fuera: túnel público de Cloudflare (servicio `visor-tunel`); el link cambia si el túnel se reinicia y queda en `resultados/live/link_publico.txt` (el vigilante lo actualiza y avisa). App de escritorio en Rust en `experimentos/visor/app`, instalada con `instalar.sh` en `~/.local/bin/irbpp-visor` (aparece en el menú como «Visor IR-BPP»; repetir `instalar.sh` tras cambiarla). En Hyprland arranca sola en modo `--widget` dentro del escritorio especial «visor» y **Super + I** la muestra o la esconde (`~/.config/hypr/config/visor_irbpp.lua`). Página para claude.ai escrita pero NO publicada (`experimentos/visor/claude/`, usuario pidió no hacerla por ahora).
- **Memoria:** General y ABC usan ~4 GB por proceso (nubes de 100 000 puntos, ya en float32); Kitchen ~1,6 GB. El ajuste de la red usa ~7,7 GB. systemd-oomd ya mató un ajuste una vez: a las colas secundarias ponerles `MemoryMax` y `OOMScoreAdjust=500`.
- Python del proyecto: `~/miniconda3/envs/irbpp/bin/python` (Python 3.7, torch 1.13, pybullet 3.2.1).
- Registros en `resultados/logs/`. El widget de escritorio (`~/.local/share/progreso-widget/widget.py`) muestra la caja 3D en vivo y el avance; lee todo del servidor del visor, así que basta con editar `experimentos/visor/tareas.json`.

## 7. Resultados hasta el 23-12

Referencia: IR-BPP en Kitchen 38,5 % (cajas 1–40, física original; paper 39,2 %); en las cajas 41–60, 42,4 % con física original y 41,7 % con física rápida.

| Técnica | Resultado | Estado |
|---|---|---|
| «Probar antes de soltar» (E2–E5, 3 o 5 candidatos) | −0,4 a −0,6 puntos; sin la red, −7,5 | Descartada |
| Simular hasta el final con futuros al azar (`--rollouts`) | Piloto: 0,00 ± 0,07 por decisión | Descartada |
| Red + huecos tapados | −1,5 ± 0,9 | Descartada |
| Promedio en 4 giros (`--rot-avg`) | −2,3 ± 1,0 | Descartada |
| Rescate al final (`--rescue 32`) | +0,33 en promedio en 101–200: agregó objetos en 10 de 100 cajas (en 41–60, +0,4 ± 0,4) | Se conserva siempre |
| Ajuste fino de la pose (`--refine`), grilla de 1 cm (`--fine`) | +0,01 ± 0,53 (1–40) | Descartadas |
| Elegir la cara de apoyo (`--faces`) | −1,0 a −1,3 | Descartada |
| Corregir nubes de objetos cóncavos (`--fix-clouds`) | −0,4 ± 1,1 | Descartada |
| **Pesos aprendidos sin física** (13 medidas, `--geo-weights`) | **BlockOut +2,28 ± 0,53 en 101–200** (72,4 % vs 70,1 %); General +0,19 ± 0,73, ABC +0,41 ± 0,49, Kitchen pierde | Solo sirve en BlockOut (poliominós) |
| Red + 13 medidas en Kitchen (`--geoq-weights`) | Ninguna medida ayuda (mejor +0,14 ± 0,42) | Descartada |
| Juntar la red de Kitchen con la de General (peso 0,25) | Sin física +0,66 ± 0,29; con física −0,07 ± 0,38 (160 cajas) | Descartada |
| Ajuste B: 10 000 objetos más de entrenamiento con física | −0,58 ± 0,72 (60 cajas) | Descartado |
| TSDF tipo SDF-Pack (`a5/sdf.py`, física rápida, 41–60) | SDF-Pack puro −4,8 (Kitchen), −9,0 (BlockOut), −8,1 (General, 4 cajas); HM −15 y −24; junto a la red, entre −1,8 y +1,0 (ruido) | Descartado el 21-12 (ABC no se corrió) |
| Empuje v1 (bajar el mapa de alturas) | −13,0 ± 5,1 en 4 cajas; empujaba en el 94 % de los pasos | Descartado |
| Empuje v2 (nota Q del objeto siguiente + filtro de 10°) | Cajas 41–60, física completa, con rescate: umbral 0,02 +0,43 ± 0,71 (10 mejor / 3 peor / 7 igual); umbral 0,05 −0,34 ± 0,98 (7 / 5 / 8) | No pasa la regla (≥ +1 y > 2 EE); sin diferencia clara |
| Ajuste B v2: 60 000 objetos, física rápida, red cada 10 000 | Selección en 41–60 (física rápida): ninguna de las 6 redes supera a IR-BPP (la mejor, 20 000 objetos: −0,15 ± 0,85; la peor, 50 000: −4,55 ± 1,49). Confirmación en 101–200 (física completa, sin rescate): 38,81 vs 38,82, −0,01 ± 0,53 (31 mejor / 38 peor / 31 igual) | Descartado el 22-12 |
| **Reacomodo dentro de la caja** (medición sin física, `experimentos/reacomodo/techo.py`) | 60 cajas (41–100): moviendo un objeto por vez, el que cerraba la caja entra en 31 de 60, +1,92 ± 0,33 (+1,68 ± 0,29 con un solo reacomodo por caja); moviendo hasta dos, 39 de 60, +2,78 ± 0,39. La «mudanza» sola sirve en 30 de las 31. No revisa estabilidad | Supera +1: se programó con física |
| **Reacomodo con física** (`--rearrange 12`), exploración desde cajas ya cerradas | Sobre IR-BPP + rescate: 41–60 +0,99 ± 0,41 (7 mejor / 0 peor / 13 igual); 61–100 +2,30 ± 0,57 (18 / 0 / 22; 42,0 % vs 39,7 %). Sobre solo asentar: 41–60 +0,30 ± 0,48; **61–100 +1,91 ± 0,51** (16 / 1 / 23); las 60 juntas +1,37 ± 0,39 | Cumple la regla en 61–100; confirmado después en 101–200 |
| **Asentar + reacomodo, confirmación** (`--rescue 32 --rearrange 12 --asentar-primero`, desde cero, física completa) | **Kitchen 101–200: 40,83 ± 0,70 %. Sobre solo asentar (39,48 %) +1,35 ± 0,30 (27 mejor / 0 peor / 73 igual); sobre IR-BPP + rescate (39,15 %) +1,68 ± 0,31 (35 / 0 / 65).** Solo asentar aporta +0,34 ± 0,13. Entraron 31 objetos moviendo otro, 23 al primer intento | **Funcionó: primera mejora confirmada en Kitchen con física.** Acción extra del robot, reportar aparte |
| Solo asentar (`--solo-asentar`, control): antes de cerrar, dejar asentar la caja y reintentar | Sobre IR-BPP + rescate: 41–60 +0,68 ± 0,44; 61–100 +0,39 ± 0,21; las 60 juntas +0,49 ± 0,20 (7 / 0 / 53). Desde cero se repite en 44, 46 y 51 (+8,0, +7,2, +1,1) | No llega a +1 solo; es el primer paso del método y la base justa para medir el reacomodo |
| **Reacomodo en BlockOut**, exploración 41–60 (24-12, desde cero, física completa, mismo método que en Kitchen) | Método 72,26 % vs 71,05 % de IR-BPP + rescate y del control: +1,21 ± 0,62 (5 mejor / 0 peor / 15 igual). Son 1,95 errores estándar; casi la mitad viene de la caja 41 (+11,5). Rescate y solo asentar no cambiaron ninguna caja. Entraron 6 objetos moviendo otro, en 26 intentos de reacomodo | No pasa la regla (> 2 EE) por poco |
| **Reacomodo en BlockOut**, 61–100 (24-12, 40 cajas juzgadas solas, regla fijada antes) | Método 72,01 % vs 71,57 % del control y de IR-BPP + rescate: +0,44 ± 0,16 (7 mejor / 0 peor / 33 igual). Entraron 7 objetos moviendo otro, en 47 intentos; solo asentar no cambió ninguna caja; el rescate agregó objetos en 2 de 40 (+0,14 ± 0,10) | **No pasa: la ganancia es real pero chica (< +1).** No se confirma en 101–200 |

Hallazgos que conviene recordar:
- En las cajas cerradas de Kitchen, 29,5 % del volumen queda en huecos tapados. La caja se cierra cuando llega un objeto grande que ya no cabe.
- La física **ayuda** a IR-BPP: sin física 37,8 %, con física 42,4 % (+4,6 ± 1,4 en las cajas 41–60: 14 mejores, 0 peores, 6 iguales). Los objetos se asientan al caer.
- A veces la caja se cierra antes de que los objetos terminen de acomodarse: con un poco más de simulación entra el que no cabía.
- Restaurar una caja es exacto (error 0), pero al volver a asentarla los objetos quedan entre 0,2 y 1,6 cm distintos en cada repetición (cajas 42 y 88). Una caja suelta no prueba nada.
- Límites del reacomodo que hay que reportar: se acepta la misma simulación que se probó (un robot tendría que repetir el movimiento) y el método tiene hasta 12 intentos contra 1 del control (24 de los 28 reacomodos logrados en 41–100 salieron al primero).
- En 50 de 54 objetos cóncavos de Kitchen la nube de puntos es ~17 % más grande que la malla.

## 8. Ideas pendientes

- **Empuje v3** (si la v2 muestra señal): velocidades 2, 5 y 8 cm/s en vez de 3 y 10 (a 10 cm/s el objeto se desliza hasta 7,5 cm e inclina algo en 1 de cada 4 o 5 pruebas), umbral alto, quizás 8 direcciones.
- **Reacomodo dentro de la caja (idea en curso, ver sección 12):** cuando el objeto no cabe, dejar asentar la caja y, si no basta, mover uno ya puesto y accesible a otro lugar y colocar el nuevo. Inspirado en PUN (Song et al., CoRL 2023) y en el reacomodo estable de arXiv 2507.09123, que solo usan cajas. Sin probar: usar un lugar temporal encima de la pila, mover dos objetos (sin física, +2,78 frente a +1,92) y los otros datasets.
- **Medida de cabida para objetos grandes** (tipo MACS / Sum-of-Squares) junto a la nota de la red.
- Diagnóstico: cuándo se perdió el último lugar donde cabía el objeto que cerró la caja.

## 9. Estado del arte relevante

- Búsqueda al decidir con **cajas** y casi siempre con objetos futuros conocidos: MCTS en Zhao 2021 y CDRL (2022b); Puche y Lee 2022; PCT con MCTS (arXiv 2504.04421); Fang et al. 2026 (arXiv 2601.02649).
- Irregulares: SDF-Pack (Pan et al., IROS 2023, arXiv 2307.07356; TSDF desde el mapa de alturas, +3,9 % sobre HM con buffer 1); Wang y Hauser (HM); Huang et al. 2022 (arXiv 2211.09382, offline); OPA-Pack 2025 (compacidad 0,413 vs 0,420 de IR-BPP); Angelini y Carricato 2026 (SDF + CMA-ES, ~25 s/objeto); RASP 2025.
- Reacomodo: PUN (Song et al., CoRL 2023) y arXiv 2507.09123, ambos con cajas. GOPT (arXiv 2409.05344) describe MACS. AR2L (NeurIPS 2023) optimiza el peor caso pero requiere reentrenar.
- Notas largas por tema en `research_notes/Técnicas para mejorar IR-BPP/`.

## 10. Instalación (ya hecha)

```bash
conda create -n irbpp python=3.7.7 -y && conda activate irbpp
pip install -r IR-BPP/requirements.txt      # torch 1.13.0, pybullet 3.2.1 (se compila), rtree 0.9.7…
python tests/test_restore.py
```
Datasets y modelos: enlaces de Google Drive en `IR-BPP/README.md`.

## 11. Dónde está el resto (fuera del repositorio)

- **Google Doc «G1 – Combinatoria»** (id `1PU5VBcS5j78Pk9mXzyTmJ5g2O641u_sdiqZVHAP9bX8`): pestañas Resumen (sección de Sergio), Bitácora · integrante 2, Experimentos · integrante 2 y Lecturas · IR-BPP Sergio Codoceo.
  - Bitácora: la entrada más reciente arriba, solo días hábiles; lo del fin de semana va en la entrada del lunes, marcado «(sábado 19)». Formato: título «DD de diciembre · Sergio Codoceo» y viñetas Hice / Resultado / Sigue / Trabado en. Escribir «probar antes de soltar», no «A5».
  - Antes de editar, respaldar el documento completo en `~/Documentos/G1-respaldos/`.
- **Borrador del paper:** https://claude.ai/artifact/GS95QvpNaZzYDYTiQtbaVQ — verificar autores de Ha (2017), CDRL (2022b) y OPA-Pack (2025).
- **Síntesis de los papers:** https://claude.ai/artifact/FTNqMHJ2MwAYijcCAYEFyc
- **Guía de factibilidad:** https://claude.ai/artifact/22p5NT9UrJQNRF7xZSq9na
- **Repositorio público:** https://github.com/bejnaj/3d-Bin-Packing

## 12. Pendientes

- [x] Empuje v2 en 41–60 (umbrales 0,02 y 0,05): no pasa la regla.
- [x] Se pasa al reacomodo dentro de la caja (22-12); el empuje v3 queda en pausa.
- [x] Reacomodo: medir el techo sin física (22-12: +1,92 ± 0,33, supera +1). `evaluate_a5.py --log-cierre` guarda el estado al cerrarse cada caja (unidad `cierres`, corrida `cierres_dev`, 41–100) y `experimentos/reacomodo/techo.py cierres_dev` lo analiza (`PROF=2` permite mover dos objetos). Si el techo supera +1 con claridad, programar el método con física completa, empezando por la «mudanza» (cambiar un objeto de lugar una sola vez, sin lugar temporal). Regla: el objeto movido puede sobresalir en su lugar temporal, pero al final todo queda bajo los 30 cm.
- [x] Reacomodo: programar la «mudanza» con física completa (`a5/rearrange.py`, `--rearrange 12` junto con `--rescue 32`). Solo actúa cuando la caja se cerraría; si falla, la caja se restaura.
- [x] Reacomodo: exploración con física en 41–100 desde las cajas ya cerradas (`reac_dev_cierre`; control en `reac_control_asentar`). Máximo 2 procesos: cada uno llega a 3,6 GB.
- [x] **Reacomodo: confirmado en 101–200, desde cero (23-12): +1,35 ± 0,30 sobre solo asentar.** Corridas `reac_conf_metodo` y `reac_conf_asentar`, referencia `E0_101_200`, commit `5cc794a`; comparar con `python3 experimentos/reacomodo/comparar_confirmacion.py`.
- [x] Reacomodo en BlockOut (24-12): no pasa la regla. 41–60 +1,21 ± 0,62 y 61–100 +0,44 ± 0,16 (`experimentos/reacomodo_blockout_dev.sh` y `reacomodo_blockout_61_100.sh`; corridas `blockout_*` y `blockout61_*`).
- [ ] Probar el reacomodo en General y ABC (General y ABC usan más memoria: medirla antes de fijar los procesos).
- [x] Referencia `E0_101_200` (terminada el 22-12).
- [x] Ajuste B v2: no pasa la regla (−0,01 ± 0,53 en 101–200).
- [ ] Guía de seguimiento con los resultados del 19 al 22-12 (la pestaña Experimentos se puso al día el 22-12).
- [x] Commit y push del código del 21-12. Desde el 21-12 se trabaja directo en `main` (la rama `arreglo-rutas-modelo` quedó igual a `main` y ya no se usa).
- [ ] Verificar las referencias marcadas en el borrador del paper.
