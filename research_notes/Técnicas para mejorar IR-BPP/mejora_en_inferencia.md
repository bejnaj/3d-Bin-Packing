# Mejorar una política DRL preentrenada en inferencia o con adaptación barata (aplicado a IR-BPP, 1 objeto visible)

Contexto: IR-BPP (Zhao et al. 2023, ACM TOG, arXiv 2212.02094), Rainbow DQN que puntúa ≤500 candidatos sobre un mapa de alturas; 1 objeto visible, sin búfer; i3 + GTX 1660; sin reentrenar desde cero. Ya fallaron: top-K + simular + valor de mapa de alturas, valor con objetos futuros aleatorios, rollouts Monte Carlo con la política, promedio de Q sobre rotaciones (TTA) y rasgos manuales sumados a Q. Lo único que ganó fue una heurística lineal aprendida con CEM, y solo en BlockOut.

Nota de método: se hicieron ~17 consultas o lecturas. Las cifras vienen de las páginas arXiv/HTML o de los PDF leídos; donde solo hubo resumen de buscador, se indica.

## 1. Búsqueda en tiempo de decisión con futuro desconocido (MCTS/expectimax, Gumbel, SGBS, EAS, aumentos, ensambles): ¿qué está probado en bin packing con 1 objeto visible?

### Takeaway
No encontré ningún trabajo que muestre ganancias claras de búsqueda en tiempo de decisión en empaquetado 3D online con **solo 1 objeto visible**. Todos los éxitos de MCTS en empaquetado usan objetos conocidos por adelantado (lookahead o búfer). Con futuro desconocido, la mejora sobre la política base es mínima, de unas décimas de punto, lo que coincide con lo que observaron ustedes. Las técnicas fuertes de NCO (EAS, SGBS, POMO) dependen de poder **re-resolver la misma instancia** completa, algo que el empaquetado online no permite.

### Cited Findings
- **MPC-3D-BP / MPC-PCT** (Fang, Zhou, Wang, Zhu, Wang, 2026, preprint arXiv, sin venue revisado en la página): plantea el empaquetado con lookahead como control predictivo y lo resuelve con MCTS. Usa un prior de exploración que mezcla la política RL con una política aleatoria y una penalización auxiliar por espacio desperdiciado (λ=0,5). Horizonte N=4 objetos conocidos. Más allá del horizonte, el siguiente objeto se trata como muestreado de una distribución D estimada del dataset offline, y la hoja se evalúa con un crítico aprendido V(s_{t+N}). Unos 100 ensayos MCTS cuestan ~10 s por colocación (PCT puro <1 s). No describe un motor de física. — [arXiv 2601.02649 (HTML)](https://arxiv.org/html/2601.02649)
  - Utilización (Tabla 1). Realista, en distribución: PCT 53,95 %, MCTS plano 54,02 %, MPC-PCT 54,98 % (**+1,0 pt** con 4 objetos conocidos). Bajo cambio de distribución: PCT 46,0 %, MPC-PCT 52,6 % (+6,6 pt). Virtual: 55,2 → 57,7 %. — [arXiv 2601.02649](https://arxiv.org/html/2601.02649); el valor de MCTS plano (54,02 / 46,79) viene del resumen de buscador de la misma tabla.
  - Ablación (realista): sin el prior adaptativo, 54,10 % (overall) y 47,23 % (shift). Sin la penalización de desperdicio, 54,94 % frente a 54,98 %, un aporte casi nulo. — [arXiv 2601.02649](https://arxiv.org/html/2601.02649)
  - No reporta resultados con N=0 o N=1. — idem
- **Deliberate Planning on PCT** (Zhao, Xu, Yu, Hu, Zhu, Du, Xu, 2025, IJRR según arXiv): para lookahead y búfer, enumera **solo** los objetos visibles. Los desconocidos se colapsan en una hoja valorada con V(·) y **no se muestrean objetos futuros virtuales**. Usa MCTS con caché global, que "casi reduce a la mitad" el tiempo de decisión. Solo trabaja con cajas, sin objetos irregulares. — [arXiv 2504.04421v4](https://arxiv.org/html/2504.04421v4)
  - Dato útil: al integrar subsoluciones, elegir por **"Maximum State Value"** da 60,5 / 46,9 / 41,4 %. Esto queda por debajo de "Maximum Volume" (66,6 / 61,5 / 48,7 %) y del ensamble espacial (76,9–81,2 %). Elegir por el valor aprendido rindió peor que una regla simple de volumen. — [arXiv 2504.04421v4](https://arxiv.org/html/2504.04421v4)
- **Zhao et al. 2021, CDRL** (AAAI 2021): MCTS sobre permutaciones de los k objetos de lookahead, con "alucinación" de colocaciones futuras en el mapa de alturas. Requiere objetos conocidos. — [arXiv 2006.14978](https://arxiv.org/pdf/2006.14978); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/16155/15962)
- **MCTS con búfer** (estilo AlphaGo, con rollouts; arXiv 2208.07123): también depende de varios objetos disponibles. — [arXiv 2208.07123](https://arxiv.org/pdf/2208.07123)
- **Efficient Active Search** (Hottung, Kwon, Tierney, ICLR 2022): ajusta por instancia solo un subconjunto de parámetros. EAS-Emb ajusta los embeddings, EAS-Lay una capa residual nueva en el decodificador y EAS-Tab una tabla que modifica probabilidades sin backprop. TSP100: gap 0,074 % → 0,048 %. CVRP200 (generalización): 5,35 % → 0,45 %. JSSP 10×10: 8,0 % → 3,7 %. Costo: horas para 10k instancias en una V100. La búsqueda corre por instancia y reconstruye muchas veces la **misma** instancia, así que exige conocerla completa. — [ar5iv 2106.05126](https://ar5iv.labs.arxiv.org/html/2106.05126); [ICLR](https://iclr.cc/virtual/2022/poster/6761)
- **SGBS** (Choo, Kwon, Kim, Jae, Hottung, Tierney, Gwon, NeurIPS 2022): beam search de ancho fijo que poda con la política y expande con rollouts. Combinado con EAS, cada uno mejora al otro. Probado en TSP, CVRP y FFSP, todos problemas deterministas con instancia conocida. Código: [github.com/yd-kwon/sgbs](https://github.com/yd-kwon/sgbs). No obtuve las cifras de gap (solo leí el abstract). — [arXiv 2207.06190](https://arxiv.org/abs/2207.06190v3)
- **Gumbel AlphaZero/MuZero** (Danihelka, Guez, Schrittwieser, Silver, ICLR 2022): reemplaza la selección heurística de AlphaZero por Gumbel-top-k sin reemplazo más un paso de mejora de política. Garantiza mejora de política aun con **pocas simulaciones**. Implementado en `mctx`. — [ICLR](https://iclr.cc/virtual/2022/poster/6418); [mctx](https://github.com/deepmind/mctx)
- **Ensamble espacial** (Deliberate Planning on PCT): es un ensamble de subárboles, no de políticas, pensado para empaquetado a gran escala. — [arXiv 2504.04421v4](https://arxiv.org/html/2504.04421v4)

### Inferences
- La evidencia más cercana (MPC-PCT) usa justo la idea de "muestrear futuros desde la distribución del dataset + crítico en la hoja", y aun así gana solo +1 pt en distribución, **con 4 objetos ciertos**. Con 1 objeto visible, la parte cierta del árbol tiene un solo nivel y lo demás es valor esperado, que es esencialmente lo que ustedes probaron. Era razonable esperar una ganancia de ~0. El MCTS plano de esa tabla (+0,07 pt) apunta en la misma dirección.
- Donde la búsqueda sí aporta mucho es bajo **cambio de distribución** (+6,6 pt). Si en algún dataset (Kitchen o ABC) el modelo público fue entrenado con otra distribución o otra física, ahí la búsqueda o el prior mixto tienen más margen que en distribución.
- La penalización de desperdicio aportó casi nada en la ablación. No conviene invertir en rediseñar la recompensa de búsqueda.
- EAS y SGBS no se trasladan tal cual: piden re-resolver la misma instancia y en el empaquetado online el futuro no se conoce. Su variante adaptable es **"active search a nivel de distribución"**: ajustar una capa pequeña (estilo EAS-Lay o EAS-Tab) sobre muchas secuencias del dataset y luego fijarla. Eso equivale a un fine-tuning barato (ver sección 3). El CEM lineal que ganó en BlockOut ya es una versión de esto.
- Gumbel aplica a planificación con pocas simulaciones, pero no resuelve la estocasticidad del objeto siguiente. Para eso existe Stochastic MuZero (Antonoglou et al., ICLR 2022), que no verifiqué en esta búsqueda.

### Gaps
- No encontré ningún paper con MCTS o expectimax en empaquetado online con **exactamente 1 objeto visible** y ganancias reportadas.
- No obtuve las cifras de SGBS ni el hardware y los tiempos de MPC-PCT (el apéndice quedó truncado).
- No hay evidencia de ensambles de **varias políticas** DRL en empaquetado 3D.
- No hay evidencia sobre TTA o aumentos estilo POMO en empaquetado. Lo único disponible es su propio resultado negativo con rotaciones.

## 2. RL distribucional: ¿sirve usar la distribución del retorno (cuantiles, CVaR) al decidir para subir la utilización media?

### Takeaway
No hay evidencia de que elegir acciones por CVaR o por cuantiles en inferencia mejore el retorno **esperado**. La literatura reporta mejoras en métricas de riesgo (cola inferior) a costa o sin cambio de la media. Además, la regla estándar de selección por CVaR puede ser teóricamente inconsistente. En empaquetado, el enfoque robusto existente (AR2L) se aplica en el entrenamiento, no en la selección.

### Cited Findings
- Lim y Malik (NeurIPS 2022) muestran que la regla estándar de selección por CVaR en RL distribucional (Dabney et al. 2018) puede no converger ni al CVaR dinámico ni al estático. Proponen otro operador. — [NeurIPS 2022](https://proceedings.nips.cc/paper_files/paper/2022/file/c88a2bd0e793550d0e885aa6e31ca277-Paper-Conference.pdf)
- Los trabajos con medidas espectrales de riesgo en QR-DQN reportan CVaR más alto para todo α, no mayor media. El costo crece con el número de cuantiles. — [arXiv 2501.02087](https://arxiv.org/pdf/2501.02087)
- Con α=1, la distorsión CVaR se reduce al retorno esperado. Bajar α enfatiza los resultados malos. — [arXiv 2106.06317](https://arxiv.org/pdf/2106.06317) (marco general, no empaquetado)
- **AR2L** (Pan, Chen, Lin, NeurIPS 2023): optimiza una suma ponderada de retorno esperado y retorno en el peor caso, con un atacante que permuta la secuencia, sobre PCT. Lo comparan con CPPO (PPO con restricción CVaR). Es reentrenamiento, no selección en inferencia. Sin ataque, PCT logra 76,6 % y CDRL 74,1 % (discreto, 1 objeto observable para la política). Bajo ataque NB=20, PCT cae a 40,5 % y CDRL a 51,0 %. — [NeurIPS 2023 PDF](https://papers.nips.cc/paper_files/paper/2023/file/a345ed605675c7c484e740a8ceaa6b45-Paper-Conference.pdf)

### Inferences
- En el C51 de Rainbow de IR-BPP, puntuar con un cuantil superior (optimista) o con CVaR es barato, unas líneas de código. Aun así, la literatura no lo respalda para subir la media. Si se prueba, conviene tratarlo como un experimento de 10 minutos con expectativas bajas.
- Hay un uso más prometedor de la distribución: **desempatar** entre candidatos con Q esperado casi igual, prefiriendo baja varianza. Ayudaría si hay mucho caos de física. No encontré evidencia publicada de esto, así que es hipótesis.

### Gaps
- No hay estudios de selección sensible al riesgo en empaquetado con DQN distribucional.

## 3. Ajuste fino post-hoc con poco cómputo (EAS, ajuste por instancia, RL offline, clonación desde búsqueda lenta, shaping)

### Takeaway
La evidencia más aplicable es **ASAP** (Fang, Weng, Ban, 2025): congelar la red que propone candidatos y ajustar solo una pequeña política de **selección** entre los mejores candidatos. Da entre +0,6 y +2,3 pt sobre PCT en 3D-BPP tras la adaptación, y su arquitectura ya rinde más antes de adaptar. Esa estructura coincide con la de IR-BPP (≤500 candidatos puntuados). Junto con EAS-Lay o EAS-Tab, respalda la idea de "ajustar solo una cabeza o capa pequeña", que es barata en una GTX 1660.

### Cited Findings
- **ASAP** (Han Fang, Paul Weng, Yutong Ban; arXiv 2501.17377, v3 de enero de 2026; venue no confirmado): descompone la decisión en una política de *propuesta* (congelada) y una de *selección* (ajustada por gradiente sobre la nueva distribución). Utilización 3D-BPP antes → después de adaptar, PCT frente a PCT+ASAP sin MAML:
  - ID-Large discreto: 70,0→70,2 frente a 72,9→73,5
  - OOD-Small discreto: 79,5→80,3 frente a 81,8→83,9
  - OOD-Large continuo: 53,1→53,3 frente a 54,2→56,1
  - Ajustar PCT completo apenas mejora (+0–0,8). Ajustar solo la selección da +0,6 a +2,3.
  - En la parte que leí no aparecen los pasos ni el cómputo de la adaptación. Tampoco se menciona código.
  - — [arXiv 2501.17377v3](https://arxiv.org/html/2501.17377v3)
- **GOPT** (Xiong et al. 2024) usa meta-aprendizaje más fine-tuning de la política de selección para adaptarse a la distribución de prueba (resumen de buscador, sin cifras verificadas). — [ResearchGate GOPT](https://www.researchgate.net/publication/384351006_GOPT_Generalizable_Online_3D_Bin_Packing_via_Transformer-Based_Deep_Reinforcement_Learning)
- **EAS-Lay / EAS-Tab**: una sola capa residual nueva, o una tabla sin backprop, basta para reducir mucho el gap manteniendo los pesos originales fijos. — [ar5iv 2106.05126](https://ar5iv.labs.arxiv.org/html/2106.05126)
- **Clonación o imitación desde búsqueda**: DDTS (Zhu et al., CIKM 2021) aprende por imitación políticas de selección y poda de nodos para acelerar una búsqueda en árbol en 3D-BPP offline a gran escala. — [ACM DL](https://dl.acm.org/doi/pdf/10.1145/3459637.3481933). Ranked Reward (Laterre et al. 2018) aplica estilo Expert Iteration/AlphaZero a bin packing con recompensa relativa al propio desempeño. — [PDF](https://rlg.mlanctot.info/papers/AAAI19-RLG-Paper13.pdf)
- **Survey** (Machine Learning for the Multi-Dimensional BPP, 2023): sugiere imitación si hay datos de expertos. — [arXiv 2312.08103](https://arxiv.org/html/2312.08103v1)

### Inferences
- La receta más alineada con la evidencia para IR-BPP es esta:
  1. Mantener la red preentrenada congelada como **propuesta** (top-K por Q).
  2. Entrenar una cabeza de **selección** pequeña sobre esos K: lineal o MLP sobre [Q, rasgos del candidato, rasgos del mapa de alturas resultante].
  3. Entrenarla con la utilización final como objetivo, mediante CEM/ES o REINFORCE, en el simulador **con física** o en el rápido validado.

  Es lo que ya funcionó en BlockOut (CEM lineal), pero con la arquitectura de ASAP. La diferencia clave con sus intentos fallidos es que la selección se **aprende sobre episodios completos**, en vez de estimarse por decisión con rollouts ruidosos.
- Sumar rasgos manuales a Q "a mano" falló. Que fallara la combinación fija no implica que falle una combinación **aprendida** por episodio. ASAP y su resultado en BlockOut sugieren que el problema está en los pesos, no en los rasgos.
- Cómputo: ASAP y EAS-Lay ajustan muy pocos parámetros. CEM con ~10–50 parámetros y ~100–200 episodios por generación es factible en un i3. El cuello de botella es PyBullet, no la GPU.
- Para Kitchen o ABC, donde no se gana, ASAP muestra las mayores ganancias en OOD. Si los modelos públicos de esos datasets tienen alguna discrepancia con el entorno local (física, escalas), la selección adaptada es el candidato natural.
- Expert iteration o DAgger desde una búsqueda lenta solo sirve si la búsqueda lenta es mejor que la política. Sus resultados dicen que con 1 objeto visible no lo es, así que esta vía tiene poco fundamento aquí.

### Gaps
- No obtuve el número de episodios o pasos de adaptación de ASAP ni su tiempo de cómputo.
- No encontré RL offline desde decisiones registradas aplicado a empaquetado 3D.

## 4. Empaquetado online específico: DRL + búsqueda en prueba (PCT+MCTS, Fang 2026, Zhao 2025). ¿Sirven con 1 objeto visible?

### Takeaway
No directamente. Los tres usan lookahead o búfer: Zhao 2025 enumera solo objetos visibles y Fang 2026 usa N=4 conocidos. Con 1 objeto, el árbol degenera en "un nivel + valor aprendido". Lo transferible es (a) el prior de exploración mixto política/aleatorio, útil bajo cambio de distribución, y (b) la advertencia de que elegir por el valor aprendido puede ser peor que una regla simple.

### Cited Findings
- MPC-PCT: +1,0 pt en distribución y +6,6 pt bajo cambio, con N=4, ~10 s por objeto, sin cifras para N≤1. — [arXiv 2601.02649](https://arxiv.org/html/2601.02649)
- Deliberate Planning on PCT: los desconocidos se representan con V(·), sin muestreo de virtuales. "Maximum State Value" rinde por debajo de reglas de volumen. Solo cajas. — [arXiv 2504.04421v4](https://arxiv.org/html/2504.04421v4)
- AR2L observa que la mayoría de los métodos (salvo PCT) ven solo el primer objeto, y evalúa con 1 objeto observable. — [NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/a345ed605675c7c484e740a8ceaa6b45-Paper-Conference.pdf)

### Inferences
- No conviene invertir más en búsqueda por decisión para IR-BPP con 1 objeto. La literatura y sus experimentos coinciden.
- Para mencionarlo en la tesis o el informe: "la búsqueda en tiempo de decisión requiere información futura cierta (lookahead) para dar ganancias; con 1 objeto visible el beneficio es ~0". Es un hallazgo negativo con respaldo bibliográfico.

### Gaps
- No hay métodos de búsqueda en prueba evaluados en objetos irregulares con física.

## 5. Explotar la distribución conocida de objetos del dataset (futuros muestreados)

### Takeaway
La única evidencia directa es MPC-PCT, que modela el objeto más allá del horizonte como muestreado de la distribución D del dataset. Su aporte en distribución es pequeño (+1 pt, combinado con 4 objetos ciertos). Ningún trabajo aísla el valor de "muestrear futuros del dataset" con 1 objeto visible. La forma más eficaz de explotar la distribución parece ser **entrenar o ajustar con ella** (ASAP, CEM por dataset), no muestrearla en cada decisión.

### Cited Findings
- MPC-PCT usa un objeto siguiente ~ D (estimada offline) y un crítico V en la hoja. — [arXiv 2601.02649](https://arxiv.org/html/2601.02649)
- Zhao 2025 explícitamente no muestrea virtuales. — [arXiv 2504.04421v4](https://arxiv.org/html/2504.04421v4)
- ASAP se adapta a la distribución de prueba ajustando la selección: +0,6–2,3 pt. — [arXiv 2501.17377v3](https://arxiv.org/html/2501.17377v3)

### Inferences
- Para datasets con pocas formas distintas (BlockOut, con poliominós fijos), el conocimiento de la distribución ya queda capturado al ajustar pesos por dataset. Esto explica por qué el CEM ganó ahí. En Kitchen o ABC, la diversidad de formas hace que una heurística lineal capture menos. Una cabeza de selección algo más expresiva (MLP pequeño sobre los top-K) y entrenada por dataset sería el siguiente paso lógico.

### Gaps
- No encontré estudios que cuantifiquen el valor de conocer la distribución de objetos con 1 objeto visible en empaquetado irregular.
