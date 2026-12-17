# Contexto del proyecto para Claude Code

Este archivo resume todo lo hecho hasta el 11-12-2026 en sesiones con Claude (claude.ai). Léelo antes de trabajar en este repositorio.

## 1. Usuario y forma de trabajar

- **Usuario:** Sergio Codoceo, estudiante PUCV, grupo G1 («integrante 2» en el documento del grupo). Solo él trabaja en este repositorio; el resto del grupo usa otros repositorios.
- **Idioma:** español (Chile). Explicaciones simples y concretas, sin tecnicismos innecesarios. Si algo es una estimación y no un dato medido, decirlo.
- **Equipo:** Intel Core i3 de 10.ª generación (4 núcleos / 8 hilos), NVIDIA GTX 1660 (6 GB, CUDA), **CachyOS** (Linux basado en Arch; shell por defecto fish).
- **Decisión de cómputo:** no se usan servidores externos. No se reentrena IR-BPP (≈48 h con 16 procesos en el paper; en el i3 sería más de una semana, estimado). Se trabaja con los **modelos preentrenados**.

## 2. Objetivo de la investigación

Mejorar el rendimiento de **IR-BPP** (Zhao, Pan, Yu y Xu, 2023, *Learning Physically Realizable Skills for Online Packing of General 3D Shapes*, ACM TOG, arXiv 2212.02094) en 3D Bin Packing **online** con objetos irregulares y física, en ~2 meses, y escribir un paper.

- **Métrica principal:** utilización (volumen de objetos / volumen del contenedor). Decisión cerrada.
- **Segundo objetivo (desde el 10-12):** bajar el **tiempo**. Reportar dos números: tiempo de decisión por objeto y tiempo total por secuencia.
- **Restricción:** menos de ~1 s de decisión por objeto.
- **Fragilidad:** era el enfoque inicial (07-12); está en pausa, posible extensión.

## 3. IR-BPP en datos (del paper)

| Aspecto | Valor |
|---|---|
| Contenedor | 32 × 32 × 30 cm, mapa de alturas de 1 cm |
| Objeto | Nube de 1024 puntos |
| Rotaciones | Solo eje vertical, pasos de π/4 (8) |
| Candidatos | Vértices convexos de regiones factibles; tope 500 (se observan hasta 868). Si sobran, el código conserva los 500 más bajos en altura (`binPhy.py`, ~línea 211) |
| Algoritmo | Rainbow DQN, simulación PyBullet hasta el reposo |
| Utilización online | General 44,5 % · BlockOut 71,0 % · Kitchen 39,2 % · ABC 34,0 % |
| Con buffer de 10 | General 55,7 % · BlockOut 78,0 % · Kitchen 57,8 % |
| Mejor heurística | MTPE 37,3 % (General) · BLBF 61,9 % (BlockOut) · HM 32,6 % (Kitchen) |
| Tiempo de decisión | 0,02 a 0,04 s por objeto |
| Evaluación estándar | 2000 secuencias por dataset (`test_sequence.pt`) |

## 4. Contenido de este repositorio

| Ruta | Qué es |
|---|---|
| `IR-BPP/` | Copia del código oficial (https://github.com/alexfrom0815/IR-BPP, commit `0951c4c`, 21-01-2026, licencia MIT), sin cambios salvo quitar imágenes del README |
| `a5/lookahead.py` | Idea principal **«probar antes de soltar»** (en notas antiguas: «A5») |
| `evaluate_a5.py` | Evalúa IR-BPP con y sin la idea en las mismas secuencias; guarda `resultados/<nombre>/episodios.csv` y `resumen.json` |
| `tests/test_restore.py` | Prueba guardar/restaurar con PyBullet real (sin datasets) |
| `experimentos/protocolo.md` | Plan de experimentos E0–E6 |
| `README.md` | Instalación y uso |

### Archivos clave de IR-BPP
- `IR-BPP/tools.py` → `test()`: bucle de evaluación (`dqn.act(state, mask)` + `env.step(action)`); `get_mask_from_state`, `registration_envs`.
- `IR-BPP/agent.py` → `act()`: valores Q distribucionales (`(online_net(state) * support).sum(2)`) y argmax.
- `IR-BPP/environment/physics0/binPhy.py` → `PackingGame`: `reset(index)`, `cur_observation()` (genera candidatos y **el siguiente objeto real**), `step()` (coloca, simula, actualiza mapa de alturas, avanza la cola).
- `IR-BPP/environment/physics0/Interface.py` → wrapper PyBullet (`addObject`, `simulateToQuasistatic`, `disableObject`, listas `objs`, `objsDynamic`, `meshDict`).
- `IR-BPP/environment/physics0/space.py` → `Space`: `heightmapC`, `shot_whole()` (rayos, `numThreads=16`), `get_possible_position()`.
- En evaluación `globalView = True`: los objetos ya colocados siguen dinámicos y pueden moverse.

### Errores conocidos del código original
- `elementWise` no está declarado en `arguments.py`, pero solo se lee si no hay `--selectedAction`.
- `only_simulate_current` **sí** está declarado (`--only-simulate-current`, apagado por defecto). Según el paper (sección 3.4.2) se entrenó con los objetos ya puestos **fijos** y se evalúa con todos moviéndose, aunque el comando del README no incluye esa opción.
- El README de IR-BPP dice `--data_name`, pero el código lee `--dataset`.

## 5. La idea principal: «probar antes de soltar»

Sin reentrenar, en cada objeto:
1. La red de IR-BPP da un Q a cada candidato; se toman los K mejores (`--rank q`) o los K más bajos (`--rank height`, baseline incómodo).
2. Para cada uno: `save_state` → `step` sobre el entorno base → medir → `restore_state` (quita cuerpos nuevos, `p.restoreState` o reposición de poses con velocidad cero, restaura `space`, `item_creator` y listas).
3. Puntaje = recompensa + γ · valor del contenedor; se ejecuta el mejor. Si el objeto termina el episodio (no cabe), puntaje −1e6.

Puntaje del contenedor (`--value`), **nunca usa el siguiente objeto real** (sería trampa, dejaría de ser online):
- `none`: solo recompensa. Como todos los candidatos estables suman el mismo volumen, equivale a «IR-BPP evitando caídas».
- `heightmap` (principal): premia contenedor bajo y parejo (`-(altura media + beta·rugosidad)`, escalado ×10).
- `q`: promedio del mejor Q de la red para 3 objetos al azar del dataset (más lento).

**Estado:** escrito pero **nunca ejecutado con IR-BPP real**. La lógica de guardar/restaurar solo se probó con un simulador falso. Probablemente haya errores en la primera corrida: depurar con calma.

## 6. Plan de experimentos (tabla también en el Google Doc, pestaña Experimentos)

| # | Configuración | Opciones | Datos |
|---|---|---|---|
| E0 | IR-BPP original | `--k 1` | Kitchen, 20 y luego 200 secuencias (esperado ≈39,2 %) |
| E1 | Sanidad de restore | `--k 1 --force-trial` | Kitchen, 20; debe igualar E0 |
| E2 | Solo recompensa | `--k 3/5/10 --value none` | Kitchen, 200 |
| E3 | Regla de altura (principal) | `--k 3/5/10 --value heightmap` | Kitchen, 200 |
| E4 | Valor con la red | `--k 5 --value q --samples 3` | Kitchen, 200 |
| E5 | Baseline incómodo | `--k 5 --rank height --value heightmap` | Kitchen, 200 |
| E6 | Evaluación final | mejor de E2–E4 vs E0 y E5 | 4 datasets, 2000 |

Éxito: +2–3 puntos de utilización sobre E0 en Kitchen, con <1 s por decisión. Reportar media y error estándar; misma secuencia de inicio (`--start-index 1`).

## 7. Plan de 8 semanas y siguientes ideas

| Semanas | Trabajo |
|---|---|
| 1–2 | Instalar, reproducir IR-BPP (E0, E1), profiling con `cProfile` y diagnóstico de pérdidas (A1) |
| 3–4 | «Probar antes de soltar» (E2–E5), **guardando cada prueba** para entrenar B2 |
| 5 | B2 (predictor de estabilidad) para filtrar candidatos antes de simular; optimizaciones de código según el profiling |
| 6 | Si sigue lento: B1 (destilación). Si no: A3 (más candidatos con pre-ranking) o A6 (ajuste fino de la pose) |
| 7–8 | Evaluación completa y redacción |

Ideas (estado «por probar»):
- **A1** diagnóstico + profiling · **A2** simetrías del contenedor · **A3** más candidatos con pre-ranking · **A4** rotaciones π/8 · **A6** ajuste fino de pose.
- **B2 predictor de estabilidad** (recomendado para tiempo): red pequeña que predice estabilidad/estado del contenedor sin simular; los datos salen gratis de las pruebas de «probar antes de soltar».
- **B1 destilación:** red rápida que imita a «probar antes de soltar»; solo si sigue siendo lento.
- **B3** ajuste corto con RL: no conviene en el i3.
- Optimizaciones de código candidatas (medir antes): actualizar el mapa de alturas solo localmente en vez de `shot_whole`; `numThreads=16` en `rayTestBatch` con 4 núcleos; pasos de `simulateToQuasistatic`; espera activa en modo no bloqueante.

Pendiente ofrecido: agregar a `a5/lookahead.py` el registro de cada prueba (estado, candidato, estable sí/no, recompensa, mapa resultante) para el dataset de B2.

## 8. Instalación en CachyOS (en curso el 11-12)

```bash
nvidia-smi
sudo pacman -S --needed git base-devel spatialindex
# Miniconda: https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh  (en fish: conda init fish)
git clone https://github.com/bejnaj/3d-Bin-Packing.git && cd 3d-Bin-Packing
conda create -n irbpp python=3.7.7 -y && conda activate irbpp
pip install -r IR-BPP/requirements.txt      # torch 1.13.0, pybullet 3.2.1 (se compila), rtree 0.9.7…
python -c "import torch, pybullet, trimesh, cv2; print(torch.__version__, torch.cuda.is_available())"
python tests/test_restore.py
```

Luego: descargar datasets (Kitchen primero) a `IR-BPP/dataset/<nombre>/` y modelos preentrenados a `IR-BPP/models/` (enlaces de Google Drive en `IR-BPP/README.md`), y correr E0:

```bash
python evaluate_a5.py --k 1 --episodes 20 --dataset kitchen \
  --locmodel IR-BPP/models/<modelo_kitchen> --device 0 \
  --samplePointsNum 1024 --selectedAction 500 --resolutionA 0.02 --resolutionH 0.01
```

## 9. Estado del arte relevante para el paper

- Búsqueda al decidir ya existe con **cajas** y casi siempre con objetos futuros conocidos: MCTS en Zhao 2021 y CDRL (2022b); Puche y Lee 2022 (buffer + simetrías); planificación sobre PCT (Zhao et al. 2025, arXiv 2504.04421); Fang et al. 2026 (arXiv 2601.02649, MCTS + crítico, +4 %).
- No se encontró búsqueda al decidir sobre IR-BPP en online puro, ni destilación en packing irregular (búsqueda del 10-12-2026). La novedad es aplicarlo a irregulares con física; citar esos trabajos.
- Otros: OPA-Pack 2025 (fragilidad sobre IR-BPP, compacidad 0,413 vs 0,420); Angelini y Carricato 2026 (SDF + CMA-ES, ~25 s/objeto); RASP 2025 (45 % vs 51,9 % de IR-BPP en sus datasets); PCT 2022 (75,8 % con cajas); CDRL 70,9 %.

## 10. Dónde está el resto (fuera del repositorio)

- **Google Doc «G1 – Combinatoria»** (id `1PU5VBcS5j78Pk9mXzyTmJ5g2O641u_sdiqZVHAP9bX8`): pestañas Resumen (sección de Sergio), Bitácora · integrante 2 (la más reciente arriba; solo días hábiles, sin entradas de sábado ni domingo; formato Hice / Resultado / Sigue / Trabado en; en el texto usar «probar antes de soltar», no «A5»), Experimentos · integrante 2 (tabla E0–E6), Lecturas · 3d Bin Packing (fichas; los papers que no sirven se anotan con el porqué, no se borran).
- **Borrador del paper** (intro, estado del arte, referencias): https://claude.ai/artifact/GS95QvpNaZzYDYTiQtbaVQ — verificar autores de Ha (2017), CDRL (2022b) y OPA-Pack (2025).
- **Síntesis de los papers:** https://claude.ai/artifact/FTNqMHJ2MwAYijcCAYEFyc
- **Guía de factibilidad (rellenada):** https://claude.ai/artifact/22p5NT9UrJQNRF7xZSq9na — conclusión: factible si se mejora la decisión sin reentrenar.

## 11. Pendientes

- [ ] Terminar la instalación en CachyOS y correr `tests/test_restore.py`.
- [ ] Descargar Kitchen y su modelo; correr E0 (20 y 200 secuencias) y E1.
- [ ] Profiling con `cProfile` y diagnóstico (A1).
- [ ] Registrar cada prueba de «probar antes de soltar» para B2.
- [ ] Correr E2–E5 y llenar la tabla de Experimentos y la bitácora.
- [ ] Verificar las referencias marcadas en el borrador del paper.
