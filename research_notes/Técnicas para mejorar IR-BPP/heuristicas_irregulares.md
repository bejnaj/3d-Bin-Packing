# Heurísticas y métodos geométricos para empaquetar objetos 3D irregulares (online, 1 objeto a la vista)

Contexto de comparación: IR-BPP (Zhao et al. 2023, ACM TOG, arXiv 2212.02094). Online: General 44,5 %, BlockOut 71,0 %, Kitchen 39,2 %, ABC 34,0 %. Heurística lineal aprendida del estudiante (13 rasgos de heightmap): gana en BlockOut (+2,3), empata en General/ABC, pierde en Kitchen.

## 1. Heurísticas de colocación para objetos irregulares/no convexos (HM, DBLF, MTPE, BLBF, SDF, FFT)

### Takeaway
La heurística clásica más fuerte en irregulares es HM (minimizar la suma del heightmap tras colocar). El único criterio publicado que le gana de forma clara en un montaje casi idéntico al nuestro (heightmaps de arriba y de abajo, 8 rotaciones de π/4, objetos YCB, física) es la **minimización de SDF truncado (SDF-Pack)**: un rasgo de "cercanía 3D" que los rasgos de contacto en heightmap no capturan. Los métodos de FFT y los de CMA-ES con geometría real (árboles de esferas) muestran que gran parte de la ganancia viene de **no aproximar el objeto como prisma**.

### Cited Findings
**IR-BPP: definiciones y números de las heurísticas base**
- MTPE = pose con el centro de masa más bajo; HM = mínimo aumento de volumen visto desde arriba; BLBF = colocación más abajo, más a la izquierda y más al fondo; FF = primera colocación factible — [Zhao et al. 2023, arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- Utilización online (General / BlockOut / Kitchen): FF 36,2/43,0/26,4; MTPE 37,3/58,4/32,2; HM 35,8/59,5/32,6; BLBF 36,6/61,9/32,0; IR-BPP 44,5/71,0/39,2. ABC: FF 25,0; MTPE 29,3; HM 27,4; BLBF 28,7; IR-BPP 34,0; aleatorio 22,0 — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- En IR-BPP los candidatos salen de regiones conexas del heightmap (Δz ≤ 1 cm); el contorno se simplifica con RDP y **solo los vértices convexos** pasan a ser candidatos (la esquina frontal-izquierda-inferior de la caja envolvente). Se ordenan por altura y se quedan los primeros N=500 (media 195,7 en General y 140,3 en Kitchen). Rotaciones: π/4 (8) en General y Kitchen, π/2 (4) en BlockOut. No hay inclinación: un único reposo estable precalculado — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- El paper dice que los puntos sobre regiones cóncavas no tienen cono normal y por eso nunca son candidatos. No trata el anidamiento como mecanismo: en Kitchen solo observa que la política aprende a meter fruta en los bowls antes de taparlos con tablas — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- Tiempo por objeto: heurísticas 0,02–0,03 y IR-BPP 0,04 (unidad no indicada en el extracto; parecen segundos) — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)

**Wang & Hauser: Heightmap-Minimization (HM)**
- Paper original: "Stable bin packing of non-convex 3D objects with a robot manipulator", F. Wang y K. Hauser, ICRA 2019. Es offline (conjunto conocido) y suma restricciones de estabilidad y de factibilidad del robot — [arXiv 1812.04093](https://arxiv.org/abs/1812.04093)
- Versión de revista: "Dense Robotic Packing of Irregular and Novel 3D Objects", IEEE T-RO (preprint 2021) — [PDF](https://motion.cs.illinois.edu/papers/TRO2021-Wang-DenseRoboticPacking-preprint.pdf)
- Fórmula de HM: score = c·(X+Y) + Σᵢⱼ H'c[i,j], donde H'c[x+i,y+j] = max(Ht[i,j]+Z, Hc[x+i,y+j]) (Ht es el heightmap superior del objeto) y c es una constante pequeña; menor es mejor. DBLF = Z + c·(X+Y). Z es la altura libre más baja, calculada analíticamente con el heightmap inferior del objeto (Hb) contra el del contenedor (Hc) — [T-RO preprint](https://motion.cs.illinois.edu/papers/TRO2021-Wang-DenseRoboticPacking-preprint.pdf)
- Según los autores, HM minimiza los huecos que ya no se pueden llenar y favorece la estabilidad, porque empuja a que la base del objeto calce con el terreno. En su figura 3, **HM anida cuatro bowls uno dentro de otro** y deja sitio para una caja, mientras DBLF los reparte — [T-RO preprint](https://motion.cs.illinois.edu/papers/TRO2021-Wang-DenseRoboticPacking-preprint.pdf); [arXiv 1812.04093](https://arxiv.org/abs/1812.04093)
- Búsqueda priorizada: primero en 3D (yaw, X, Y) sobre las orientaciones de reposo plano estable. Solo si falla se busca en 5D (roll y pitch). Únicamente **3,2 % de los objetos (320/10 000)** necesitaron este respaldo, y la búsqueda 5D sistemática tarda **522 s, unas 15 veces más** — [T-RO preprint](https://motion.cs.illinois.edu/papers/TRO2021-Wang-DenseRoboticPacking-preprint.pdf)
- Tabla I, pedidos de 10 objetos (offline). Éxito sin solapamiento: HM 99,9 %, DBLF 98,4 %, MTA 88,9 %, GLS 78,9 %. Con todas las restricciones: HM 97,1 %, DBLF 96,3 %, MTA 86,3 %. Tiempo con todas las restricciones: HM 34,9 s, DBLF 50,1 s, MTA 95,4 s. Según los autores, las colocaciones mejor puntuadas por HM suelen ser estables más a menudo — [T-RO preprint](https://motion.cs.illinois.edu/papers/TRO2021-Wang-DenseRoboticPacking-preprint.pdf)
- Limitación declarada: al suponer una superficie de apoyo plana para completar la geometría oculta, se sobreestima la forma de objetos cóncavos como los bowls — [T-RO preprint](https://motion.cs.illinois.edu/papers/TRO2021-Wang-DenseRoboticPacking-preprint.pdf)
- "Robot Packing with Known Items and Nondeterministic Arrival Order" (Wang & Hauser, RSS 2019): conjunto de objetos conocido y orden desconocido. Propone NDOP (certificar que todo orden es empaquetable) y QOP (política cuasi-online). Verificar una política es NP-completo y QOP tiene dificultades con 10 objetos. Sirve poco para nuestro caso, porque supone que se conoce el conjunto de objetos — [PDF RSS 2019](https://motion.cs.illinois.edu/papers/RSS2019-Wang-RobotPackingNondeterministic.pdf)

**SDF-Pack (minimización de SDF truncado), el más trasladable a nuestro caso**
- J.-H. Pan, K.-H. Hui, X. Gao, S. Zhu, Y.-H. Liu, P.-A. Heng y C.-W. Fu, IROS 2023 (pp. 10612–10619). Código: github.com/kwpoon/SDF-Pack — [arXiv 2307.07356](https://arxiv.org/abs/2307.07356)
- Score (menor es mejor): F = (α/V_o)·Σ_{voxels del objeto} Φ(x+w, y+d, z+h) + β·(1 − ∛(V_o/(W·D·H))) + γ·z. Φ es el **SDF truncado del contenedor**, construido a partir del heightmap escaneado. El primer término es el TSDF medio en el volumen que ocuparía el objeto y premia quedar cerca, **en 3D y a cualquier altura**, de objetos y paredes, aunque no haya contacto. El segundo favorece orientaciones alineadas con los ejes y el tercero la altura baja — [arXiv 2307.07356](https://arxiv.org/pdf/2307.07356)
- Montaje muy parecido al de IR-BPP: entradas compartidas (heightmap superior del contenedor y heightmaps superior e inferior del objeto), Z más profunda por heightmap, prueba de estabilidad con polígono de soporte, solo rotaciones en el plano xy cada π/4, simulación física y 96 objetos (71 de YCB y 25 de Rutgers APC) — [arXiv 2307.07356](https://arxiv.org/pdf/2307.07356)
- Tabla I, 1000 casos con secuencia fija, buffer de 1 (equivale a online). Formato: volumen empaquetado / compacidad / n.º de objetos. Random 8786 / 0,35 / 23,05; FF 12 436 / 0,43 / 32,34; DBL 13 971 / 0,47 / 34,85; MTA 14 003 / 0,47 / 35,30; **HM 14 483 / 0,49 / 36,34; SDF-Pack 15 055 / 0,51 / 37,38**. Es decir, +3,9 % de volumen sobre HM y +7,8 % sobre DBL — [arXiv 2307.07356](https://arxiv.org/pdf/2307.07356)
- Velocidad con buffer K=5: SDF-Pack 1,45 s por objeto, frente a MTA 1,73 s, DBL 1,35 s y HM 1,21 s (CPU de un hilo; solo el TSDF se calcula en GPU). Después de cada colocación, el TSDF se actualiza solo en la zona local donde cambió el heightmap — [arXiv 2307.07356](https://arxiv.org/pdf/2307.07356)
- Con buffer, HM "tiende a poner primero los objetos pequeños" porque aumentan poco el heightmap. SDF-Pack frente a un GA+DBL: 16 357 contra 15 788 cm³ de volumen, con 1,47 s contra 22,84 s por objeto — [arXiv 2307.07356](https://arxiv.org/pdf/2307.07356)

**Spectral packing con FFT (métrica de colisión y de proximidad)**
- "Dense, Interlocking-Free and Scalable Spectral Packing of Generic 3D Objects", Q. Cui, V. Rong, D. Chen y W. Matusik, ACM TOG 42(4), art. 141, 2023 — [PDF MIT](https://cdfg.csail.mit.edu/pdf/journal/2023-cui-dense-interlocking-free-and-scalable-spectral-packing-of.pdf); [DSpace](https://dspace.mit.edu/handle/1721.1/152166)
- Con objetos y contenedor voxelizados, la colisión se calcula como correlación por FFT para **todas las traslaciones a la vez**: 0,003 s en una rejilla de 240×123×100, frente a 9,4 s por fuerza bruta. Puntuación = métrica de proximidad (correlación del objeto con el campo de distancias del contenido, también por FFT) + penalización de altura p·q_z³. Se muestrean orientaciones con ángulos de Euler (3D completo). La ausencia de interlocking se garantiza con un flood-fill sobre la métrica de colisión — [PDF MIT](https://cdfg.csail.mit.edu/pdf/journal/2023-cui-dense-interlocking-free-and-scalable-spectral-packing-of.pdf)
- Escala: 670 objetos en 40 s con una densidad cercana al 36 %, y 6596 objetos en 2 h al 37,30 %. Es offline y orientado a impresión 3D, sin gravedad ni estabilidad — [DSpace/MIT News vía búsqueda](https://dspace.mit.edu/handle/1721.1/152166)

**Gripper-aware dense packing (CMA-ES sobre 5 DoF con geometría real)**
- T. Qin, C. McCann, B. Calli y J. Xiao (WPI), arXiv 2609.22062 (sept. 2026, preprint) — [arXiv 2609.22062](https://arxiv.org/html/2609.22062)
- Score = suma ponderada de 8 términos: volumen, distancia al centroide, gap, altura, frontera, colisión, límites y orientación (los de factibilidad pesan unas 10 veces más). CMA-ES optimiza x, y y una rotación eje-ángulo de 3 parámetros, con población 128, hasta 200 generaciones y 3 reinicios, evaluados en GPU por lotes. Z sale del heightmap. Los objetos se representan con **árboles de esferas, no prismas**. La inclinación se penaliza (cono duro de 45°) — [arXiv 2609.22062](https://arxiv.org/html/2609.22062)
- Resultados sobre objetos impresos en 3D: 95,59 % ± 6,06 de utilización (3,56 s por objeto), frente a HM de baja resolución 77,66 % (0,42 s) y HM de alta resolución 82,35 % (1,04 s). En la ablación, usar geometría tipo prisma baja a 80,00 % y quitar el "consolidation push" a 70,62 %. Con YCB: 82,45 %. Los autores sostienen que los proxies tipo prisma impiden que los vecinos encajen en las concavidades y que los heightmaps sesgan la orientación según la alineación con la rejilla — [arXiv 2609.22062](https://arxiv.org/html/2609.22062)

### Inferences
- **El rasgo "aumento del heightmap" del estudiante ya es, en esencia, HM.** Si su heurística empata con IR-BPP, ya supera ampliamente a HM (35,8 % en General y 27,4 % en ABC), así que añadir más rasgos de heightmap probablemente rinda poco.
- **Hipótesis fuerte para Kitchen: el conjunto de candidatos.** IR-BPP solo propone la esquina de la caja envolvente en vértices convexos de regiones del heightmap. Para meter una taza dentro de un bowl, o fruta dentro de un bowl, hace falta una posición *centrada en la cavidad*, que normalmente no está en ese conjunto. Ningún score, aprendido o no, elige un candidato que no existe. Experimento barato: añadir candidatos densos (rejilla cada 1–2 cm) o el centroide de cada región cóncava y su mínimo local, y medir Kitchen con HM y con la heurística lineal.
- **Rasgo nuevo candidato: TSDF medio en el volumen del objeto (como SDF-Pack).** Los rasgos actuales miden contacto (fondo, pared, lados), es decir, distancia cero. El TSDF también premia la *cercanía sin contacto* y es 3D, así que captura el ajuste a la altura del objeto y no solo en su base. Se calcula con el mismo heightmap (voxelizar por debajo de la superficie) más una transformada de distancias, y el coste ronda 1 s por objeto en CPU o mucho menos en GPU. Es el único criterio publicado con evidencia directa de superar a HM en un montaje casi igual al nuestro (+3,9 % de volumen).
- Las orientaciones fuera del eje vertical aportan poco en la evidencia de Wang & Hauser: el respaldo 5D solo se usó en el 3,2 % de los casos. Eso cuadra con el resultado negativo del estudiante al elegir otras caras de apoyo.
- La FFT haría viable evaluar *todas* las traslaciones (y no solo ~200 candidatos) en milisegundos. Combinada con la idea anterior, resolvería el problema del conjunto de candidatos sin perder velocidad.

### Gaps
- No pude leer Angelini & Carricato 2026 (AIS 2026, repositorio Unibo): el PDF devuelve 403. [Enlace](https://cris.unibo.it/retrieve/2139604d-b225-4f9b-95dd-637d8fe8a648/Angelini-Carricato_AIS2026_Published.pdf). No hay datos verificados.
- SDF-Pack no reporta resultados por categoría (cóncavos frente a convexos) ni con la caja de 32×32×30 de IR-BPP. El tamaño del contenedor no quedó claro en lo que extraje.
- No encontré la definición de "first-fit by voxel" en una fuente primaria.

## 2. Métodos que explotan el anidamiento o apilamiento de cóncavos, o eligen orientaciones 3D completas

### Takeaway
No encontré ningún método online publicado que trate el anidamiento de forma explícita. La evidencia es indirecta: HM anida bowls cuando la cavidad es visible desde arriba en el heightmap, los métodos con geometría real (árboles de esferas, SDF, FFT) permiten encajar objetos en concavidades, y en Kitchen la mayor ganancia viene de *ordenar* (buffer), es decir, de no tapar las cavidades antes de llenarlas.

### Cited Findings
- HM anida cuatro bowls y elige la orientación boca arriba porque así minimiza el espacio no usado. DBLF elige la orientación que baja el centro de gravedad y desperdicia espacio — [arXiv 1812.04093](https://arxiv.org/abs/1812.04093); [T-RO preprint](https://motion.cs.illinois.edu/papers/TRO2021-Wang-DenseRoboticPacking-preprint.pdf)
- Usar geometría tipo prisma en lugar de árboles de esferas baja la utilización de 95,59 % a 80,00 %. Los autores lo atribuyen a que el prisma impide encajar en concavidades, como en sus objetos en L — [arXiv 2609.22062](https://arxiv.org/html/2609.22062)
- IR-BPP con buffer (entrenado con K=10). Kitchen: 39,2 % online, 44,3 % con K=3, 48,8 % con K=5 y 57,8 % con K=10. General: 44,5 → 45,3 → 47,5 → 55,7. BlockOut: 71,0 → 71,7 → 74,8 → 78,0. ABC: 34,0 → 35,3 → 37,4 → 41,0 — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- Kitchen: la política aprende a meter fruta en los bowls antes de cubrirlos con tablas — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- Cui et al. muestrean orientaciones 3D completas (ángulos de Euler) y eligen la de menor coste; el método es offline y sin gravedad — [PDF MIT](https://cdfg.csail.mit.edu/pdf/journal/2023-cui-dense-interlocking-free-and-scalable-spectral-packing-of.pdf)
- La búsqueda no encontró otros trabajos que combinen colocación robótica con anidamiento de bowls y tazas, aparte de la línea de Wang & Hauser (búsqueda propia; solo aparecieron patentes industriales y tareas de apilar bowls en benchmarks de manipulación, como RoboTwin en [arXiv 2610.23479](https://arxiv.org/pdf/2610.23479)).

### Inferences
- Kitchen es el dataset que más gana con el buffer (+18,6 puntos con K=10, frente a +11,2 en General). Eso sugiere que su dificultad es sobre todo **de previsión**: qué no tapar todavía. Un score lineal y miope no lo captura. Un rasgo barato que podría ayudar es una penalización por **"cavidad abierta cubierta"**: volumen del hueco bajo el objeto que estaba abierto hacia arriba (el estudiante ya tiene "vacío oculto bajo el objeto", pero no distingue entre cavidad útil y hueco sin salida) o un premio por *dejar* cavidades accesibles.
- Un rasgo de anidamiento explícito: fracción del volumen del objeto que queda por debajo del borde superior local, o sea, cuánto "se hunde" en una concavidad (H_c alrededor mayor que la Z de su base). En el heightmap aparece como Z por debajo del máximo de Hc en un anillo alrededor de la huella.
- Si la cavidad de una taza o un bowl no es visible desde arriba (taza boca abajo, o reposo estable de lado), el heightmap no puede anidar nada. Elegir el reposo "boca arriba" para los cóncavos tiene sentido *solo* combinado con candidatos centrados en la cavidad. El estudiante probó elegir la cara de apoyo sin ese cambio en los candidatos, lo que podría explicar el resultado negativo (esto es una hipótesis).

### Gaps
- No hay medidas publicadas de cuánto anidamiento ocurre en las soluciones de IR-BPP para Kitchen, ni de qué porcentaje de objetos de Kitchen tiene cavidad útil.

## 3. Aprender pesos o funciones de ranking (CEM, GP, hiper-heurísticas, LLM) y su generalización

### Takeaway
La literatura de GP e hiper-heurísticas (Burke, Hyde, Kendall y otros, 2009–2012) muestra que las heurísticas evolucionadas pueden reutilizarse en problemas no vistos, con un compromiso explícito entre especializar y generalizar. Los trabajos recientes con LLM (EoH, FunSearch) se centran casi siempre en refinar *la función de puntuación* y dan resultados mixtos al compararlos con baselines humanas. Ninguno trabaja con objetos irregulares.

### Cited Findings
- Allen, Burke, Hyde y Kendall (GECCO 2009), "Evolving reusable 3D packing heuristics with genetic programming": heurísticas 3D evolucionadas por GP comparadas con heurísticas humanas en el problema de la mochila 3D (cajas) — [Stirling](https://www.stir.ac.uk/research/hub/publication/694781)
- Burke, Hyde, Kendall y Woodward, "Automating the packing heuristic design process with genetic programming", Evolutionary Computation 20(1), 2012: resultados competitivos con heurísticas humanas en bin packing y mochila de 1D, 2D y 3D — [Nottingham eprints](https://eprints.nottingham.ac.uk/47386); [DOI 10.1162/EVCO_a_00044](https://api.crossref.org/works/10.1162%2FEVCO_A_00044)
- La tesis de M. Hyde (Nottingham) concluye que las heurísticas evolucionadas se reutilizan sin reajuste en problemas no vistos, con un compromiso entre especialización y generalización; incluye un capítulo sobre heurísticas online de bin packing — [tesis](https://eprints.nottingham.ac.uk/11625/1/mvh_corrected_thesis.pdf)
- Políticas matriciales para bin packing online 1D (GECCO 2011): cada opción recibe un score y se elige la de mayor valor — [PDF](https://people.cs.nott.ac.uk/pszeo/docs/publications/GECCO11-matrix-policy.pdf)
- EoH (Liu et al., ICML 2024) evoluciona funciones de puntuación para bin packing online 1D y supera a FunSearch con unas 1000 veces menos consultas al LLM — [arXiv 2401.02051](https://arxiv.org/abs/2401.02051)
- Quan, Sun y López-Ibáñez (arXiv 2509.02297, 2025), sobre 3D con cajas y restricciones (offline, camiones): el LLM se concentró casi exclusivamente en refinar la función de puntuación y no inventó estructuras como wall-building. La heurística resultante es comparable a un greedy humano; integrada en una metaheurística humana rivaliza con solvers establecidos, pero pierde eficacia al endurecer las restricciones. El 90 % de los programas iniciales generados fallaba — [arXiv 2509.02297](https://arxiv.org/pdf/2509.02297)
- "Beyond the Hype: Benchmarking LLM-Evolved Heuristics for Bin Packing" re-evalúa las heurísticas de FunSearch y EoH contra baselines humanas, con resultados mixtos según el benchmark — [arXiv 2501.11411](https://arxiv.org/pdf/2501.11411) (solo leí el resumen del buscador)
- El trabajo gripper-aware usa CMA-ES para optimizar *la pose* y no los pesos. Sus pesos (8 términos) están fijados a mano — [arXiv 2609.22062](https://arxiv.org/html/2609.22062)

### Inferences
- El enfoque del estudiante (pesos lineales aprendidos sin física) encaja en la tradición de hiper-heurísticas de "score + argmax". Esta literatura indica que el techo lo fija el *conjunto de rasgos y de candidatos*, no el optimizador. Cambiar CEM por GP o por LLM probablemente rinda menos que añadir rasgos 3D (TSDF, anidamiento) o candidatos nuevos.
- Una salida intermedia sería la GP sobre los mismos 13 rasgos (expresiones no lineales: productos, umbrales), que permitiría interacciones del tipo "si es cóncavo, premiar hundirse". La evidencia de que generalice entre distribuciones viene de cajas, no de irregulares.

### Gaps
- No encontré trabajos de GP, hiper-heurísticas o LLM aplicados a empaquetado 3D de objetos *irregulares*, ni online con física.
- No pude verificar los números concretos de Allen et al. 2009 ni de Burke et al. 2012 (solo resúmenes).

## 4. Qué rasgos importan para irregulares y cuánto margen queda (cotas superiores)

### Takeaway
No existen cotas offline exactas para estos datasets. Las mejores referencias de margen son el buffer de IR-BPP con K=10 (General 55,7, BlockOut 78,0, Kitchen 57,8, ABC 41,0) y la cota teórica de BlockOut (87,9 %). Sobre la importancia de los rasgos, las ablaciones apuntan a la geometría real (no prismas), la cercanía 3D (SDF) y la consolidación o empuje.

### Cited Findings
- Cota superior de BlockOut: 87,9 %, porque los policubos se forman con cubos de tamaño fijo. IR-BPP no reporta resultados offline ni con secuencia conocida — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- Buffer K=10 (πs & π): General 55,7 %, BlockOut 78,0 %, Kitchen 57,8 %, ABC 41,0 % — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- Sensibilidad de IR-BPP en General (base 44,5 %): duplicar los candidatos N da 42,6 %, la mitad de Δθ 42,1 %, el doble de puntos de la nube 42,2 % y la mitad del intervalo de píxel Δg 44,8 %. Es decir, una resolución más fina **no** ayuda a la política entrenada con la configuración original — [arXiv 2212.02094v2](https://arxiv.org/html/2212.02094v2)
- Ablaciones de gripper-aware: geometría prisma 80,00 % frente a 95,59 % (−15,6), sin consolidation push 70,62 % (−25) y sin pinza en la optimización 26,09 % — [arXiv 2609.22062](https://arxiv.org/html/2609.22062)
- SDF-Pack: el término de TSDF es el que distingue a SDF-Pack de HM y DBL usando los mismos candidatos y la misma búsqueda (+3,9 % sobre HM) — [arXiv 2307.07356](https://arxiv.org/pdf/2307.07356)
- MTA (máxima área de contacto) falla con objetos de contacto pequeño, como pelotas, porque puede dejarlos sin empaquetar — [arXiv 2307.07356](https://arxiv.org/pdf/2307.07356)

### Inferences
- Margen online estimado (sin buffer, por analogía): en BlockOut hay hasta 16,9 puntos hasta la cota (71,0 → 87,9). En Kitchen, el buffer muestra que existen soluciones bastante mejores (+18,6), pero exigen previsión. En General y ABC el margen visible con buffer es de 7 a 11 puntos.
- Lo de IR-BPP (más candidatos o resolución más fina no ayuda) se midió con una política *entrenada* con la configuración original. No prueba que más candidatos no ayuden a una heurística lineal re-ajustada, sobre todo en Kitchen, donde el problema serían los candidatos centrados en cavidades.
- Prioridad sugerida (de más a menos evidencia y facilidad): (1) rasgo de TSDF medio, tipo SDF-Pack; (2) candidatos extra en cavidades o rejilla densa (o FFT para todas las traslaciones); (3) rasgos de anidamiento o "cavidad cubierta" para Kitchen; (4) GP sobre los rasgos para capturar interacciones.

### Gaps
- No hay cotas offline (ni de solvers exactos ni de metaheurísticas largas) para General, Kitchen ni ABC con la caja de 32×32×30.
- No encontré estudios de importancia de rasgos (SHAP o ablación por rasgo) para heurísticas lineales en empaquetado irregular.
