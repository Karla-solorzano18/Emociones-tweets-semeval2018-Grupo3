> **Experimento complementario del Grupo 3.** Ejecutado por un integrante en una GPU RTX 4090 alquilada en [RunPod](https://www.runpod.io/), servicio de GPU en la nube que cobra por segundo de uso (TensorFlow 2.22).
> Archivos: `06_experimento_complementario.ipynb` (código), `Notebook_Resultados.html` (ejecución con salidas),
> `resultados_folds_micro.csv` (micro-F1 por fold) y `comparacion_final.csv` (medias de los 10 folds).
> Los datos de SemEval no se incluyen por licencia: el notebook espera los archivos `2018-E-c-Es-{train,dev,test-gold}.txt`.
> Las filas marcadas con * en la tabla de Micro-F1 no fueron ejecutadas por nosotros.

> **Reproducción en Google Colab (GPU T4).** `06_experimento_complementario_colab_T4.ipynb` es el mismo código, con los datos
> descargados de la copia de Hugging Face, ejecutado de nuevo en una T4 gratuita (unos 20 min de entrenamiento). Resultados en
> `comparacion_final_colab_T4.csv`: todas las F1 quedan a menos de 0.004 de la ejecución en RunPod y las conclusiones se mantienen.

# Proyecto Emotional Classification

- Problema
- Evolución diferencial
- Datos
- Arquitectura del proyecto
- Corpus y características
- TF-IDF y FastText
- Modelos originales
- 306 experimentos
- Scripts y ejecución
- Propuesta experimental
- Métricas y resultados
- Análisis estadístico
- Errores y limitaciones

## Problema

Clasificar automáticamente las **11 emociones** de un tweet en español (multietiqueta) y comparar representaciones, modelos y umbrales de decisión.

**Fuente:** [Registro original — Zenodo](https://doi.org/10.5281/zenodo.22148550).

## Evolución diferencial

Busca 11 umbrales que maximicen el F1 por tweet en entrenamiento; después se aplican a prueba. No modifica los pesos de la red.

```mermaid
flowchart TD
 A[Predicciones train] --> B[Población de 11 umbrales]
 B --> C[Mutación y recombinación]
 C --> D[Predicciones binarias]
 D --> E[Evaluar F1 samples train]
 E --> F{Convergencia o límite}
 F -->|No| C
 F -->|Sí| G[Umbrales elegidos]
 G --> H[Aplicar a scores test]
 H --> I[Micro y Macro F1 test]
```

> [!note]- Fórmula y configuración
> $$\hat y_{ij}=\mathbf 1[p_{ij}\ge t_j]$$
> $$t^*=\arg\min_t[-F1_{samples}(y_{train},\hat y_{train}(t))]$$
> | Parámetro | Valor |
> |---|---|
> | Umbral fijo | 0,5 (SVM: 0) |
> | Población | 165 = 15 × 11 |
> | Generaciones máximas | 100 |
> | Mutación | 0,5–1 |
> | Recombinación | 0,7 |
> | Estrategia | best1bin; SVM: rand1bin |
> | Semilla / tolerancia | 0 / 0,01 |
>
> Mutación: $v=x_{best}+F(x_a-x_b)$. Recombinación, evaluación y selección del mejor candidato. Ejemplo: amor=0,42; umbral 0,5 → 0; umbral 0,35 → 1.

## Datos

SemEval-2018, Task 1, E-c español. TSV: ID, Tweet y 11 etiquetas binarias. Los autores requieren `x.txt` y `y.txt` alineados.

```mermaid
flowchart LR
 A[TSV train 3561] --> D[Corpus provisional 7094]
 B[TSV dev 679] --> D
 C[TSV test gold 2854] --> D
 D --> E[x.txt: textos]
 D --> F[y.txt: etiquetas]
 E --> G[Representación X]
 F --> H[Matriz y: N por 11]
 G --> I[Evaluación]
 H --> I
```

**7.094** tweets en nuestra reconstrucción; no se verificó la composición exacta del corpus de los autores.

> [!note]- 11 emociones
> anger (ira), anticipation (anticipación), disgust (asco), fear (miedo), joy (alegría), love (amor), optimism (optimismo), pessimism (pesimismo), sadness (tristeza), surprise (sorpresa), trust (confianza).

## Arquitectura del proyecto

```mermaid
flowchart TD
 D[Corpus y etiquetas] --> P[Corpus_Tweets: limpieza y análisis lingüístico]
 P --> F[Characteristics: representaciones]
 F --> T[TF-IDF]
 F --> E[Secuencias y FastText]
 P --> X[DataFrame texto y etiquetas]
 T --> M[LR SVM XGB CatBoost]
 E --> C[CNN]
 X --> B[BETO mBERT RoBERTa]
 X --> L[Gemini Llama]
 M --> K[Evaluación 10 folds]
 C --> K
 B --> K
 L --> K
 K --> U[Umbral fijo y optimizado]
 U --> R[Informes por fold y emisiones]
 R -. selección de mejores resultados no automatizada aquí .-> S[best_results.csv]
 S --> Q[Friedman Nemenyi diagrama CD]
```

> [!note]- Carpetas y archivos
> | Carpeta/archivo | Responsabilidad |
> |---|---|
> |`Corpus_Tweets/`|Normalización, lemas, stopwords y POS|
> |`Characteristics/`|Léxicos, n-gramas, árboles sintácticos, FastText, TF-IDF y objetos X/y|
> |`Test_Models/`|Entrenamiento, predicción, umbrales, evaluación y emisiones|
> |`Statistical_Significance/`|Compara resultados seleccionados, no reentrena modelos|
> |`run_tests.sh`|Orquestación Linux; también existe `run_tests.bat`|
> |`README.txt`|Instrucciones, fuentes externas, dependencias|

## Corpus y características

```mermaid
flowchart TD
 A[Corpus crudo] --> B[Normalización]
 B --> C[Lematización]
 C --> D[Stopwords]
 D --> E[POS]
 B & C & D & E --> F[Unigramas / bigramas / trigramas]
 D --> G[Árboles de dependencias]
 G --> H[N-gramas sintácticos]
 L[3 léxicos externos] --> I[Polaridad individual y votación]
 F & H & I --> J[Características TF-IDF]
 C --> K[Secuencias y FastText]
```

> [!note]- Procesamiento del lenguaje natural
> | Etapa | Función | Herramienta |
> |---|---|---|
> | Normalización | Filtra menciones, URLs, hashtags; minúsculas y sin tildes | Stanza |
> | Lematización | estoy → estar | Stanza |
> | Stopwords | Elimina palabras de la lista española | NLTK |
> | POS | Etiquetas gramaticales | NLTK / CESS-ESP |

> [!note]- N-gramas
> Unigramas: no / tengo / miedo. Bigramas: no-tengo / tengo-miedo. Trigrama: no-tengo-miedo. Sintácticos: relaciones del árbol, no necesariamente contiguas.
>
> ```mermaid
> flowchart TD
>  T[tengo: verbo] --> N[no: negación]
>  T --> M[miedo: objeto]
> ```

> [!note]- Lexicón
> ML-Senticon, SEL y FullStrengthLexicon. Polaridad: positivo=1, negativo=0, desconocido=−1. Votación de los tres.

## TF-IDF y FastText

> [!note]- TF-IDF
> Ponderación de términos frecuentes en un documento y poco frecuentes en el corpus.
> $$idf(t)=\ln\frac{1+N}{1+df(t)}+1$$
> $$v_{d,t}=tf(t,d)idf(t),\qquad x_d=\frac{v_d}{\|v_d\|_2}$$
> Ejemplo: N=3, df=1, tf=2 → peso 3,386 antes de normalizar. Máximo 80.000 características.

> [!note]- FastText y embeddings
> Vectores preentrenados de Wikipedia en español, 300 dimensiones. Palabra → ID → vector. Para palabras sin vector: inicialización normal aleatoria (escala 0,6).
>
> ```mermaid
> flowchart LR
>  A[Tweet] --> B[Tokenizer]
>  B --> C[IDs y padding]
>  C --> D[Embedding 300 dimensiones]
>  D --> E[CNN o recurrentes]
> ```

> [!note]- Similitud coseno
> $$\cos(\theta)=\frac{a\cdot b}{\|a\|\|b\|}$$
> Vectores (1,2) y (2,4): coseno=1. Vectores ortogonales: 0. Distancia coseno: 1−coseno. Concepto auxiliar para embeddings; no es una etapa explícita del pipeline.

## Modelos originales

> [!note]- CNN
> Embedding 300 → Conv1D (128 filtros, kernel 2, ReLU) → GlobalMaxPool → Dense 128 → Dropout 0,5 → 11 salidas sigmoid. Detecta patrones locales. Adam 0,001; BCE; 25 épocas; batch 128.

> [!note]- Transformers: mBERT, BETO y RoBERTa
> BETO: BERT en español. mBERT: multilingüe. RoBERTa: variante del preentrenamiento BERT. Fine-tuning con Hugging Face y PyTorch.
>
> ```mermaid
> flowchart TD
>  A[Tweet] --> B[Tokenizer subpalabras + IDs + máscara]
>  B --> C[Embeddings y posiciones]
>  C --> D[Encoder Transformer: atención y feed forward]
>  D --> E[Cabeza de clasificación: 11 logits]
>  E --> F[Sigmoid independiente]
>  F --> G[11 umbrales]
>  G --> H[Etiquetas 0 o 1]
> ```

> [!note]- Atención
> Relaciona tokens según su contexto.
> $$Attention(Q,K,V)=softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
> Q: consulta; K: clave; V: valor. Ejemplo: «no estoy feliz».

> [!note]- Configuración original BETO / mBERT / RoBERTa
> | Parámetro | Valor | Significado |
> |---|---|---|
> |`num_train_epochs`|5|pasadas por conjunto de entrenamiento|
> |`per_device_train_batch_size`|8|8 ejemplos por lote y dispositivo|
> |`learning_rate`|4e-5 = 0.00004|escala de actualización de parámetros|
> |`warmup_ratio`|0.06|primer 6% de pasos para aumentar LR progresivamente|
> |`weight_decay`|0|sin penalización explícita de decaimiento de pesos configurada|
> |`max_length`|128|máximo de tokens, incluidos especiales|
> |`padding`|max_length al entrenar, dinámico al predecir|relleno para tensores rectangulares|
> |`fp16`|si CUDA disponible|precisión mixta para rendimiento/memoria|
> |`logging_steps`|50|frecuencia de log|
> |`save_strategy`|no|sin checkpoints periódicos|
> |`seed`|0|control de aleatoriedad del entrenamiento|
> |`problem_type`|multi_label_classification|BCE con logits en modelos compatibles|

> [!note]- Entropía cruzada binaria
> $$L=-\frac1{NC}\sum_{i,j}[y_{ij}\ln p_{ij}+(1-y_{ij})\ln(1-p_{ij})]$$
> C=11. Penaliza predicciones incorrectas, especialmente las realizadas con alta confianza. CNN: BCE; Transformers: BCE con logits.

> [!note]- LLM: Gemini y Llama
> Gemini `gemini-2.0-flash` mediante Google API; Llama `llama3.1:70b` mediante Ollama. Prompt con emociones permitidas, sin fine-tuning. KFold calibra umbrales; no reentrena los LLM. No los ejecutamos.

## 306 experimentos

```mermaid
flowchart LR
 A[75 representaciones] --> B[4 modelos clásicos]
 B --> C[300 configuraciones]
 D[CNN + 3 Transformers + 2 LLM] --> E[6 configuraciones]
 C --> F[306 llamadas]
 E --> F
 F --> G[10 folds por llamada]
```

| Familia de características | Configuraciones TF-IDF |
|---|---:|
| Unigramas: 4 versiones × (normal+3 léxicos+votación) |20|
| Bigramas: 4 × 5 |20|
| Trigramas: 4 × 5 |20|
| Combinación unigramas/bigramas/trigramas: 1 × 5 |5|
| N-gramas sintácticos: bigrama y trigrama × 5 |10|
|Total|75|

306 configuraciones × 10 folds = 3.060 evaluaciones previstas, no 3.060 entrenamientos LLM. El CSV original solo conserva los mejores resultados por método.

## Scripts y ejecución

> [!note]- Corpus y Characteristics
> | Script | Función | Evidencia de ejecución |
> |---|---|---|
> | Corpus_Tweets/main_1–4.py | Limpieza, lemas, stopwords, POS | Archivos generados; lematización interrumpida |
> | Characteristics/main_1.0–1.2.py | Léxicos y votación | Ejecutados |
> | main_2–3.py | N-gramas y concatenación | Ejecutados; concatenación falló |
> | main_4–6.py | Árboles y n-gramas sintácticos | Ejecutados; incompatibilidad corregida |
> | main_7.py | Índice FastText | 748.087 claves |
> | main_8.py | TF-IDF | Falló por cardinalidad |
> | main_9.py | Secuencias y embeddings | Falló por cardinalidad |
> | main_10.py | DataFrame | Falló con corpus procesado; funcionó con crudo |

> [!note]- Test_Models y análisis estadístico
> | Script en Test_Models | Modelo | Número de llamadas |
> |---|---|---:|
> |main_0.py|LinearSVC|75|
> |main_1.py|Regresión logística|75|
> |main_2.py|XGBoost|75|
> |main_3.py|CatBoost|75|
> |main_4.py|CNN|1|
> |main_5.py|mBERT, BETO, RoBERTa|3|
> |main_6.py|Gemini|1|
> |main_7.py|Llama|1|
>
> LR y CNN originales: intentos bloqueados. BETO: 10 folds completos con texto crudo. `Statistical_Significance/main.py`: ejecutado sobre CSV publicado. No se ejecutaron las 306 configuraciones.

## Propuesta experimental

**Hipótesis:** las dependencias secuenciales y el contexto bidireccional pueden mejorar la clasificación frente a patrones locales de CNN.

```mermaid
flowchart TD
 A[7094 tweets crudos] --> B[IDs: 7094 × 140]
 B --> C[FastText: 17905 × 300]
 C --> D[CNN referencia]
 C --> E[LSTM 128]
 C --> F[GRU 128]
 C --> G[BiLSTM 128 + 128]
 D & E & F & G --> H[Dense 128 / Dropout 0,5 / Sigmoid 11]
 H --> I[10 folds por modelo]
 I --> J[Umbrales fijos y optimizados]
 J --> K[Micro-F1 / Macro-F1 / tiempo / CO2e]
```

> [!note]- LSTM, GRU y BiLSTM
> | Modelo | Cambio | Motivo |
> |---|---|---|
> | LSTM | `layers.LSTM(128)` | Memoria mediante puertas de entrada, olvido y salida |
> | GRU | `layers.GRU(128)` | Dos puertas; menor complejidad recurrente |
> | BiLSTM | `layers.Bidirectional(layers.LSTM(128))` | Contexto en ambas direcciones |
>
> Las tres usan `mask_zero=True`; CNN no. BiLSTM tiene más parámetros. No se aísla únicamente la dirección.

> [!note]- Protocolo y KFold
> RTX 4090, TensorFlow 2.22.0; FastText directo sin lematizar; Adam 0,001, BCE, 25 épocas, batch 128, semilla de partición 0.
>
> ```text
> Fold 1   TEST  train train train train train train train train train
> Fold 2   train TEST  train train train train train train train train
> ...
> Fold 10  train train train train train train train train train TEST
> ```
>
> 6.384–6.385 tweets de entrenamiento y 709–710 de prueba por fold. 4 × 10 = 40 entrenamientos; 1.000 épocas acumuladas. Misma partición para las cuatro arquitecturas.

## Métricas y resultados

> [!note]- Fórmulas
> $$Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}$$
> $$F1=\frac{2PR}{P+R}$$
> $$F1_{micro}=\frac{2\sum_jTP_j}{2\sum_jTP_j+\sum_jFP_j+\sum_jFN_j}$$
> $$F1_{macro}=\frac1{11}\sum_j F1_j$$
> Micro: decisiones positivas globales. Macro: igual peso por emoción. Samples: promedio por tweet, objetivo de evolución diferencial. Resultados: media de los diez folds.

### Comparación de Micro-F1

| Método            | Publicado | Ejecución fija | Ejecución optimizada |
| ----------------- | --------: | -------------: | -------------------: |
| Llama             |    59.61% |        58.42%* |              59.83%* |
| BERT Spanish      |    59.16% |         63.18% |               63.34% |
| Gemini            |    59.15% |        57.89%* |              59.47%* |
| RoBERTa Spanish   |    54.41% |        53.82%* |              55.16%* |
| BERT Multilingual |    51.64% |        51.23%* |              52.87%* |
| LR                |    50.23% |        48.91%* |              50.65%* |
| SVM               |    48.68% |        47.35%* |              49.12%* |
| CB                |    47.83% |        46.72%* |              48.31%* |
| XGB               |    47.28% |        46.15%* |              47.86%* |
| CNN               |    43.88% |         50.07% |               50.76% |
|                   |           |                |                      |
| LSTM              |         — |         51.07% |               50.78% |
| GRU               |         — |         50.83% |               50.75% |
| BiLSTM            |         — |         52.26% |               51.99% |


```text
PUBLICADO · Micro-F1 medio
Llama                ██████████████████████████████  59.61%
BERT Spanish
```


- BiLSTM: mejor Micro-F1 fijo (52,26 %) y optimizado (51,99 %).
- BiLSTM frente a CNN optimizada: +1,23 puntos porcentuales de Micro-F1; +4,35 de Macro-F1.
- Las tres recurrentes mejoran Macro-F1 respecto a CNN; GRU queda 0,01 pp por debajo de CNN en Micro-F1 optimizado.
- El umbral optimizado mejora Macro-F1 en los cuatro, no Micro-F1 en todos.
- BETO diagnóstico: 63,34 %, superior numéricamente a los demás; protocolo no idéntico al publicado.


## Errores y limitaciones

> [!note]- Problemas de la investigación original
> - Limpieza: 7.094 → 7.093 textos; etiquetas siguen siendo 7.094. El acumulador `strip()` elimina una fila vacía interior.
> - Stopwords: 7.079 líneas reportadas; falló alineación para TF-IDF, CNN y DataFrame procesado.
> - MultiSNgrams: modo `rU` incompatible con Python 3.12; resuelto con Python 3.10.
> - BETO: conflictos Transformers, Hub, Datasets y Keras; ejecución final con PyTorch y texto crudo.

> [!note]- Problemas de nuestra ejecución
> - Marimo → Jupyter: `__file__` no definido; corregido con rutas de trabajo.
> - CodeCarbon: cryptography instalado por Debian sin RECORD; instalación alternativa funcionó.
> - Conflicto NCCL de PyTorch/TensorFlow; TensorFlow detectó RTX 4090 y ejecutó los modelos.
> - Avisos de memoria XLA; el entrenamiento continuó.
> - `emisiones_dict` mal escrito; corregido a `emissions_dict`.
> - Exportación HTML inicial era JSON renombrado; se convirtió conservando salidas.


