# Clasificación Temática Automática de Proyectos de Investigación H2020 (CORDIS)

**Asignatura:** Procesamiento de Datos — Máster en Ingeniería de Telecomunicación (UC3M)  
**Curso:** 2026/2027  

---

## 1. Descripción del problema y del conjunto de datos

El objetivo de este proyecto es formular, implementar y evaluar de forma crítica un sistema de **clasificación multiclase** capaz de asignar automáticamente la categoría temática de **EuroSciVoc** a los proyectos de investigación financiados por la Comisión Europea dentro del programa **Horizonte 2020 (H2020)** a partir de sus resúmenes en inglés (`summary`). Adicionalmente, se desarrolla una **extensión independiente** para cuantificar qué aporta el texto frente a los metadatos administrativos y financieros de los proyectos.

### 1.1. Origen y construcción de la variable objetivo
* **Fuente:** Portal de datos abiertos de la Unión Europea (CORDIS H2020), proporcionado en dos ficheros locales (`projects.xlsx` y `SciVocCodes.xlsx`).
* **Dimensiones iniciales:** `35.378` proyectos descritos mediante `19` variables (`projectID`, `acronym`, `title`, `summary`, `startDate`, `endDate`, `totalCost`, `ecMaxContribution`, `coordinatorCountry`, `countryContr`, `euroSciVocCode`, entre otras) y `1.013` entradas en la taxonomía EuroSciVoc.
* **Etiquetado jerárquico:**
  * Para cada proyecto se recorren sus códigos `euroSciVocCode` en orden de aparición y se selecciona el **primer código válido que alcance al menos el segundo nivel** de la jerarquía.
  * Tras descartar `3.396` proyectos sin categoría válida de nivel 2, se conservan **`31.982` proyectos (`90,40 %`)**.
  * Paralelamente se extrae la **categoría de primer nivel** (`6` grandes áreas científicas) para analizar el efecto de la granularidad taxonómica.

### 1.2. Análisis exploratorio y desbalance de clases
* **Número de clases:** **39 categorías** de segundo nivel y **6 categorías** de primer nivel.
* **Fuerte desbalance:** La categoría mayoritaria en Nivel 2 es **49 (*Biological sciences*)** con `3.464` proyectos (`10,83 %`), mientras que la minoritaria es **41 (*Other medical sciences*)** con apenas `9` proyectos (`0,03 %`), lo que supone un ratio de desbalance de **385:1**.
* **Modelos de referencia (*baseline* mayoritario):**
  * **Nivel 2 (39 clases, clase 49):** *Accuracy* = **`10,83 %`** | *Macro-F1* = **`0,0050`**.
  * **Nivel 1 (6 clases, clase 23 — *Natural sciences*, 12.523 proyectos):** *Accuracy* = **`39,16 %`** | *Macro-F1* = **`0,0938`**.
* **Características del corpus:** Los resúmenes tienen una longitud media de `265,34` palabras ($\text{DE} = 41,85$, mediana `276`, IQR `[257, 289]`, máximo `587`). El mayor volumen de inicios se concentra entre 2015 y 2019 (pico en 2019 con `4.799` proyectos), encabezados por Reino Unido (`5.027`), España (`3.928`), Alemania (`3.464`), Francia (`3.035`), Italia (`2.821`) y Países Bajos (`2.206`).

![Distribución de categorías EuroSciVoc](img/distribucion_categorias.png)
![Distribución de la longitud de los resúmenes](img/longitud_resumenes.png)
![Proyectos por año de inicio](img/proyectos_por_anyo.png)
![15 países con más proyectos](img/proyectos_por_pais.png)
![Términos más frecuentes en los resúmenes](img/nube_palabras.png)

---

## 2. Metodología

### 2.1. Protocolo experimental y prevención de fuga de datos (*data leakage*)
1. Se fija la semilla aleatoria (`random_state = 0` / `seed = 0`) en todas las etapas.
2. Se realiza una **partición estratificada** según la variable objetivo de nivel 2 en tres subconjuntos disjuntos:
   * **Entrenamiento (`train`):** `22.387` proyectos (`70,00 %`).
   * **Validación (`val`):** `4.797` proyectos (`15,00 %`), empleado exclusivamente para comparar representaciones, ajustar hiperparámetros y elegir el mejor *checkpoint*.
   * **Prueba (`test`):** `4.798` proyectos (`15,00 %`), reservado intacto para la evaluación final.
3. Todos los transformadores dependientes de los datos (vocabulario y pesos IDF de TF-IDF, entrenamiento de Word2Vec, `StandardScaler`, preprocesamiento de metadatos y pesos de clase) se ajustan **únicamente sobre `train`**.

### 2.2. Representaciones vectoriales
Se comparan tres paradigmas de representación documental:
1. **TF-IDF optimizado en validación:** Se compararon 4 configuraciones de `TfidfVectorizer` ajustadas sobre `train` (evaluadas con `LinearSVC`, `C=1.0`, `class_weight="balanced"`):
   * *Base (unigramas, sin poda, 94.717 términos):* `0,3746` Macro-F1.
   * *Podado (`min_df=5, max_df=0.5, sublinear_tf=True`, 22.557 términos):* `0,3776` Macro-F1.
   * *Podado + Bigramas (`min_df=5, max_df=0.5`, 103.145 términos):* `0,4266` Macro-F1.
   * ***Podado + Bigramas (`min_df=3, max_df=0.5, sublinear_tf=True`, 216.797 términos) — Seleccionada:*** **`0,4280`** Macro-F1 (`54,97 %` Accuracy).
2. **Word2Vec:** Entrenado desde cero con `gensim.models.Word2Vec` sobre `train` (`vector_size=100`, `min_count=2`, `workers=1`, `seed=0`, vocabulario de **`51.265` palabras**). Cada proyecto se representa por la media de los vectores de sus palabras conocidas y se encapsula en un `Pipeline` con `StandardScaler` ajustado solo sobre `train`.
3. **Embeddings contextuales (MiniLM):** Extraídos con `sentence-transformers/all-MiniLM-L6-v2` (pesos congelados, *mean pooling* y normalización $\ell_2$), generando vectores densos `float32` de **`384` dimensiones** (longitud máxima interna de `256` *tokens*).

### 2.3. Algoritmos de clasificación y ajuste de hiperparámetros
Debido al desbalance extremo entre las 39 clases, se utiliza **Macro-F1** como métrica principal (junto con **Accuracy**) y ponderación inversa por frecuencia de clase en todos los modelos:
* **Scikit-learn (`LinearSVC`):** Búsqueda del parámetro de regularización $C \in \{0{,}01, 0{,}05, 0{,}1, 0{,}5, 1{,}0, 2{,}0, 5{,}0\}$ en validación (`class_weight="balanced"`), empleando `Pipeline([StandardScaler, LinearSVC])` para Word2Vec.
* **Red Neuronal en PyTorch (`MLP`):** Búsqueda en rejilla sobre validación combinando `hidden_dim` $\in \{128, 256\}$ y `dropout` $\in \{0{,}3, 0{,}5\}$, entrenado 30 épocas con Adam (`lr=0.001`, `batch_size=64`) y `CrossEntropyLoss` ponderada. La mejor arquitectura en ambas representaciones densas fue **`hidden=256, dropout=0.5`**.
* **Fine-tuning de Transformer (`RoBERTa`):** Ajuste fino completo de `roberta-base` (124,68M de parámetros, `max_length=512` *tokens*) durante 10 épocas con AdamW (`lr=2e-5`, `weight_decay=0.01`, `batch_size=8`, `gradient_accumulation_steps=2`, `fp16`) y `CrossEntropyLoss` ponderada. El mejor *checkpoint* se obtiene en la **época 4** (Nivel 2) y en la **época 3** (Nivel 1).

![Curva de validación de LinearSVC](img/curva_validacion_svc.png)
![Curvas de aprendizaje del MLP](img/curva_aprendizaje_mlp.png)

---

## 3. Resultados experimentales

### 3.1. Comparación de modelos y representaciones (Nivel 2 — 39 categorías)

Resultados sobre el conjunto de **validación (`N = 4.797`)**:

| Modelo | Representación | Configuración óptima (Val) | Macro-F1 (Val) | Accuracy (Val) |
| :--- | :--- | :--- | :---: | :---: |
| **RoBERTa** | **Fine-tuning (texto crudo)** | **Época 4 (`max_len=512`)** | **0,4647** | **0,5524** |
| LinearSVC | TF-IDF (216.797 dims, bigramas) | `C = 1.0` | 0,4280 | 0,5497 |
| MLP (PyTorch) | MiniLM (384 dims) | `hidden=256, drop=0.5`, ép. 30 | 0,3304 | 0,4205 |
| LinearSVC | MiniLM (384 dims) | `C = 0.05` | 0,3217 | 0,4128 |
| MLP (PyTorch) | Word2Vec escalado (100 dims) | `hidden=256, drop=0.5`, ép. 14 | 0,2734 | 0,3577 |
| LinearSVC | Word2Vec escalado (100 dims) | `C = 0.01` | 0,2474 | 0,3469 |
| *Baseline* | *Clase mayoritaria (49)* | *—* | *0,0050* | *0,1083* |

![Comparación de modelos y representaciones en Nivel 2](img/comparacion_modelos_n2.png)

* **RoBERTa** obtiene el mejor resultado global (**`0,4647`** de Macro-F1 y **`55,24 %`** de Accuracy).
* La poda de vocabulario y los bigramas impulsan a **`LinearSVC + TF-IDF`** en +0,0534 puntos de Macro-F1 respecto al TF-IDF base, acercándolo a RoBERTa en exactitud global (`54,97 %`), aunque RoBERTa mantiene una ventaja clara de **+0,0367** puntos en Macro-F1 gracias a su mayor capacidad en clases menos frecuentes.
* En las representaciones densas (MiniLM y Word2Vec), el **MLP no lineal** supera sistemáticamente a `LinearSVC`.

### 3.2. Efecto de la granularidad: Nivel 2 (39 clases) vs. Nivel 1 (6 clases)

Al repetir los experimentos sobre las **6 categorías de primer nivel** de EuroSciVoc (manteniendo la misma partición, escalado e hiperparámetros):

| Modelo / Representación | Macro-F1 Val (N2: 39 clases) | Macro-F1 Val (N1: 6 clases) | Mejora ($\Delta$ Val) | Macro-F1 Test (N1) |
| :--- | :---: | :---: | :---: | :---: |
| **RoBERTa (Fine-tuning)** | **0,4647** | **0,6559** *(ép. 3)* | **+0,1912** | **0,6726** |
| LinearSVC + TF-IDF (`C=1.0`) | 0,4280 | 0,6153 | +0,1874 | 0,6392 |
| LinearSVC + MiniLM (`C=0.05`) | 0,3217 | 0,5728 | +0,2511 | 0,5846 |
| LinearSVC + Word2Vec (`C=0.01`) | 0,2474 | 0,5377 | +0,2903 | 0,5544 |

El ranking entre representaciones (**TF-IDF > MiniLM > Word2Vec**) se mantiene idéntico en ambos niveles, y **RoBERTa lidera también en el Nivel 1** con una ventaja de **+0,0334** puntos de Macro-F1 sobre `LinearSVC + TF-IDF` en test.

### 3.3. Evaluación final sobre Test e incertidumbre estadística (`N = 4.798`)

Evaluación del mejor modelo (**RoBERTa**) sobre el conjunto reservado de prueba (`4.798` proyectos) con intervalos de confianza al 95 % estimados mediante ***bootstrap* ($B = 1.000$ réplicas)**:

| Métrica (RoBERTa en Test) | Valor puntual | Error estándar (SE) | IC 95 % (Bootstrap) |
| :--- | :---: | :---: | :---: |
| **Macro-F1 — Nivel 2 (39 clases)** | **0,4548** | 0,0143 | `[0,4257, 0,4829]` |
| **Accuracy — Nivel 2 (39 clases)** | **0,5529** | 0,0072 | `[0,5394, 0,5671]` |
| **Macro-F1 — Nivel 1 (6 clases)** | **0,6726** | 0,0094 | `[0,6538, 0,6901]` |
| **Accuracy — Nivel 1 (6 clases)** | **0,7120** | 0,0066 | `[0,6982, 0,7245]` |

* Ambas métricas de validación quedan dentro de los intervalos de confianza estimados en test, lo que confirma que la selección del *checkpoint* en validación no introdujo sesgo de selección hacia ese subconjunto.
* Mientras la *accuracy* presenta una incertidumbre muy acotada ($SE \approx 0{,}7\,\%$), el *macro-F1* de Nivel 2 abarca casi 6 puntos porcentuales debido al peso equivalente que tienen las categorías con soporte mínimo ($n \le 5$).

---

## 4. Análisis de errores y diagnóstico taxonómico

![Matriz de confusión normalizada RoBERTa Nivel 2](img/matriz_confusion_nivel_2.png)
![Matriz de confusión normalizada RoBERTa Nivel 1](img/matriz_confusion_nivel_1.png)

1. **Rendimiento por categoría en test:** En Nivel 2 destacan *Medical biotechnology* (`0,706`), *Veterinary sciences* (`0,667`, $n=3$), *Philosophy, ethics and religion* (`0,639`), *Political sciences* (`0,622`), *Environmental engineering* (`0,616`) y *Clinical medicine* (`0,615`). En Nivel 1 destacan *Medical and health sciences* (`0,77`), *Natural sciences* (`0,74`) y *Social sciences* (`0,70`), frente a *Agricultural sciences* (`0,48`, la rama más minoritaria con $n=97$).
2. **Confusiones en volumen absoluto (validación Nivel 2):** Frente a la tabla normalizada (dominada por clases de 2–5 ejemplos), el análisis por volumen absoluto revela las fronteras reales entre disciplinas afines:
   * *Biological sciences* $\rightarrow$ *Basic medicine*: **78 proyectos** (`15,0 %`).
   * *Computer and information sciences* $\rightarrow$ *Electrical, electronic and information engineering*: **51 proyectos** (`11,7 %`).
   * *Clinical medicine* $\rightarrow$ *Basic medicine*: **49 proyectos** (`17,3 %`).
3. **Diagnóstico taxonómico sobre los 2.145 errores de test en Nivel 2 (`44,71 %`):**
   * **Ambigüedad multietiqueta (`49,42 %` — 1.060 casos):** Prácticamente la mitad de los «errores» corresponden a una predicción que **sí formaba parte de las etiquetas EuroSciVoc reales** asignadas al proyecto en `projects.xlsx`, pero descartadas al formular el problema como monoetiqueta.
   * **Proximidad jerárquica (`33,57 %` — 720 casos):** Un tercio de los fallos se produce entre **categorías hermanas** dentro de la misma rama de Nivel 1 (el modelo acierta el gran dominio científico y solo discrepa en la subdisciplina).

---

## 5. Extensión: ¿Qué aporta el texto frente a los metadatos?

En la Sección 6 del cuaderno se aborda la pregunta: **¿cuánto puede predecirse sin leer los resúmenes, y aporta valor combinar metadatos administrativos con texto?**

Se construyen seis variables estrictamente no textuales (`totalCost`, `ecMaxContribution`, `ratio_financiacion`, `duracion_dias`, `num_paises` extraído de `countryContr` y `coordinatorCountry`), excluyendo columnas temáticas como `topic` o `topic_title`. Todo el preprocesamiento (imputación por mediana, transformación $\log(1+x)$, `StandardScaler`, *One-Hot Encoding* y normalización $\ell_2$, generando `53` variables) se ajusta únicamente sobre `train`. Se ajusta `LinearSVC` ($C$ y peso relativo $w_{\text{meta}}$ en validación) y se evalúa en test con ***bootstrap* pareado ($B = 1.000$)**:

| Nivel | Modalidad | Hiperparámetros (Val) | Macro-F1 (Val) | Macro-F1 (Test) | Accuracy (Test) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Nivel 2 (39 clases)** | Solo metadatos | `C=0.1` | 0,0182 | 0,0198 | 0,0227 |
| **Nivel 2 (39 clases)** | Solo texto (TF-IDF) | `C=1.0` | 0,4280 | 0,4179 | 0,5409 |
| **Nivel 2 (39 clases)** | Texto + Metadatos | `C=1.0, w_meta=0.1` | 0,4251 | 0,4190 | 0,5400 |
| **Nivel 1 (6 clases)** | Solo metadatos | `C=1.0` | 0,2340 | 0,2484 | 0,3602 |
| **Nivel 1 (6 clases)** | Solo texto (TF-IDF) | `C=0.5` | 0,6242 | 0,6454 | 0,6924 |
| **Nivel 1 (6 clases)** | Texto + Metadatos | `C=0.1, w_meta=0.25` | 0,6214 | 0,6359 | 0,6751 |

![Comparación Metadatos vs Texto en Test](img/extension_metadatos_vs_texto.png)
![Top 10 categorías más predecibles solo con metadatos](img/extension_f1_solo_metadatos.png)

* **Señal estructural en Nivel 1, insuficiente en Nivel 2:** Sin leer una sola palabra, los metadatos alcanzan `0,2484` de Macro-F1 y `36,02 %` de Accuracy en Nivel 1 (con F1 = `0,51` en *Natural sciences* y `0,40` en *Engineering and technology*), capturando diferencias de formato de financiación (grandes consorcios en Ingeniería con coste mediano de `1,39 M€` y `3,31` países de media frente a becas individuales en Humanidades con `225 k€`, `1,70` países y `98 %` de financiación UE). En Nivel 2, sin embargo, los metadatos resultan insuficientes para distinguir 39 subdisciplinas (`0,0198` Macro-F1).
* **Combinar texto y metadatos no mejora el rendimiento:** El *bootstrap* pareado confirma que en Nivel 2 no existe diferencia significativa respecto a usar solo texto ($\Delta\text{Macro-F1} = +0{,}0010$, IC 95 % `[-0,0022, +0,0045]`), y en Nivel 1 la integración lineal incluso reduce significativamente la exactitud ($\Delta\text{Accuracy} = -1{,}73\,\%$, IC 95 % `[-0,0252, -0,0100]`). El resumen textual concentra prácticamente toda la señal temática.

---

## 6. Conclusiones y limitaciones

* **Conclusiones:**
  1. El *fine-tuning* de **RoBERTa** ofrece el mejor rendimiento tanto en Nivel 2 (`0,4548` Macro-F1 en test) como en Nivel 1 (`0,6726` Macro-F1, `71,20 %` Accuracy en test).
  2. La ingeniería de características sobre **TF-IDF** (poda de frecuencias + escalado sublineal + bigramas) lo convierte en una alternativa lineal altamente competitiva y económica (`0,4179` Macro-F1 en test N2; `0,6454` en test N1 con `C=0.5`).
  3. Casi la mitad de los errores de Nivel 2 (`49,42 %`) se explican por la naturaleza intrínsecamente multietiqueta de los proyectos interdisciplinares de H2020.
* **Limitaciones y trabajo futuro:** (i) reformular el problema como **clasificación multietiqueta** (*Binary Cross-Entropy*) en lugar de tomar solo la primera categoría; (ii) evaluar modelos Transformer científicos específicos (*SciBERT*, *Specter2*) con decaimiento de *learning rate*; (iii) mitigar el truncado a 256 *tokens* de MiniLM; y (iv) explorar modelos no lineales (*Gradient Boosting* o *stacking*) para la fusión de metadatos con texto.

---

## 7. Estructura del repositorio y reproducibilidad

```text
├── proyecto_final.ipynb   # Notebook completo (EDA, representaciones, modelos, evaluación y extensión)
├── README.md              # Informe técnico del proyecto
├── requirements.txt       # Dependencias de Python
├── .gitignore             # Excluye datasets pesados (.xlsx), embeddings (.npy) y checkpoints (.pt)
└── img/                   # Las 12 figuras exportadas y enlazadas en este informe
```

### Instrucciones de ejecución
1. Clonar el repositorio e instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Crear la carpeta `data/` en la raíz del proyecto y colocar los ficheros `projects.xlsx` y `SciVocCodes.xlsx` (excluidos del repositorio por tamaño).
3. Ejecutar `proyecto_final.ipynb` de principio a fin (se recomienda GPU para el *fine-tuning* de RoBERTa; el cuaderno reutiliza automáticamente los *checkpoints* y *embeddings* si ya existen en `modelos/` y `embeddings/`).

---

## Declaración de contribuciones del equipo

| Integrante | Responsabilidades principales |
| :--- | :--- |
| **Alex Vela Merrien** | Integración final del notebook, mejoras metodológicas (TF-IDF, curvas SVC/MLP), extensión de metadatos, README y GitHub. |
| **David Díaz García** | Análisis exploratorio, representaciones, entrenamiento de modelos, revisión crítica de resultados y repositorio base. |
| **Jaime Hernández Sagredo** | Modelado / evaluación comparativa, análisis de errores, revisión del informe y preparación de la presentación. |