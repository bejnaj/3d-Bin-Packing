# Protocolo de experimentos: A5 sobre IR-BPP

**Métrica principal:** utilización media (volumen de objetos / volumen del contenedor).
**Restricción:** menos de 1 s por objeto en promedio.
**Criterio de éxito:** subir al menos 2–3 puntos de utilización frente a IR-BPP en Kitchen, cumpliendo la restricción.

| # | Configuración | Comando (opciones de A5) | Datasets | Secuencias | Para qué |
|---|---|---|---|---|---|
| E0 | IR-BPP original | `--k 1` | Kitchen | 20, luego 200 | Comprobar instalación y reproducir el paper (39,2 %) |
| E1 | Sanidad de restore | `--k 1 --force-trial` | Kitchen | 20 | Debe dar lo mismo que E0 |
| E2 | A5, solo recompensa | `--k 3/5/10 --value none` | Kitchen | 200 | Efecto de simular sin estimar el futuro |
| E3 | A5, regla de altura | `--k 3/5/10 --value heightmap` | Kitchen | 200 | Configuración principal |
| E4 | A5, valor con la red | `--k 5 --value q --samples 3` | Kitchen | 200 | ¿Ayuda usar la red para el futuro? |
| E5 | Baseline incómodo | `--k 5 --rank height --value heightmap` | Kitchen | 200 | Mismo presupuesto, sin la red para elegir candidatos |
| E6 | Evaluación final | mejor de E2–E4 vs E0 y E5 | General, BlockOut, Kitchen, ABC | 2000 | Resultado del paper |

**Reglas:**
- Todas las corridas usan las mismas secuencias (`--start-index 1`).
- Reportar media y error estándar; con 200 secuencias la diferencia debe superar unas 2 veces el error estándar.
- Registrar tiempo medio por decisión en cada corrida.
- Si E3 no mejora al menos 2 puntos con K = 5, revisar el diagnóstico (A1) antes de seguir.
