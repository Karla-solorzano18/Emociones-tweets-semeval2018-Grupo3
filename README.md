# Clasificación multietiqueta de emociones en tweets en español
### Réplica y extensión · SemEval-2018 Task 1, subtarea E-c

**Proyecto 1P · Grupo 3 · Paralelo 6-2**
Quintero Peñaherrera, Nixon Joel · Solórzano Parra, Karla Patricia · Taco Paucar, Oscar Didier · Tenorio Ferrer, Byron Zósimo

Este repositorio replica el clasificador multietiqueta de emociones del registro de Zenodo
[10.5281/zenodo.22148550](https://doi.org/10.5281/zenodo.22148550) (Camacho Vázquez et al., 2026) y lo compara con
nuestra versión, bajo el mismo protocolo: validación cruzada de 10 folds (`KFold(shuffle=True, random_state=0)`),
semilla 0 y micro-F1.

---

## Resultados principales

**Réplica** (micro-F1, media ± desviación estándar de 10 folds, umbral optimizado):

| Modelo | Publicado | Nuestra réplica |
|---|---|---|
| BETO | 0.592 ± 0.014 | 0.606 ± 0.015 |
| Regresión logística | 0.502 ± 0.023 | 0.515 ± 0.017 |
| SVM | 0.487 ± 0.022 | 0.502 ± 0.016 |
| CNN + FastText | 0.439 ± 0.011 | 0.494 ± 0.012 |
| CNN con el error del código original simulado | — | 0.472 ± 0.017 |

La diferencia de la CNN se explica en parte (≈ 39 %) por un error en `process_batch` (`Characteristics/process_features.py`)
del código original: asigna a cada palabra el vector FastText de la primera palabra de su lote de 128.

**Nuestra versión** (micro-F1, mismos 10 folds, 10 % de cada fold de entrenamiento reservado como validación):

| Regla de umbral | CNN | BiLSTM |
|---|---|---|
| Fijo (0.5) | 0.471 ± 0.014 | 0.479 ± 0.013 |
| Optimizado con entrenamiento (artículo) | 0.491 ± 0.011 | 0.482 ± 0.012 |
| Optimizado con validación (nuestra propuesta) | **0.498 ± 0.011** | 0.485 ± 0.010 |

La BiLSTM no supera a la CNN (9 de 10 folds a favor de la CNN, p = 0.011). Optimizar el umbral con validación supera
al umbral fijo en la CNN en los 10 folds, pero su ventaja frente a la regla del artículo es pequeña (+0.007).

---

## Estructura

```
├── 01_datos_exploracion.ipynb     Descarga, exploración y limpieza del corpus
├── 02_replica_clasicos.ipynb      Réplica: TF-IDF + SVM y regresión logística
├── 03_replica_cnn.ipynb           Réplica: CNN + FastText y experimento del error de los embeddings
├── 04_replica_beto.ipynb          Réplica: fine-tuning de BETO
├── 05_nuestra_version.ipynb       Nuestra versión: CNN vs BiLSTM × 3 reglas de umbral
├── resultados/                    Resultados por fold (CSV) y figuras (PNG)
├── requirements.txt               Versiones de las librerías
└── README.md
```

## Datos

Corpus **SemEval-2018 Task 1: Affect in Tweets, subtarea E-c, español** (Mohammad et al., 2018): 3561 tweets de
entrenamiento, 679 de desarrollo y 2854 de prueba. Siguiendo el protocolo del artículo, se unen en un solo corpus de
7094 tweets.

**Los datos no se incluyen en este repositorio**, por las condiciones de uso de sus autores, que prohíben
redistribuirlos. Fuente oficial: http://saifmohammad.com/WebPages/SentimentEmotionLabeledData.html

Como el enlace oficial de descarga no estaba disponible, el notebook `01` los descarga automáticamente de la copia en
Parquet de Hugging Face (`SemEvalWorkshop/sem_eval_2018_task_1`, configuración `subtask5.spanish`), generada a partir
del archivo oficial. Los vectores FastText en español (`wiki.es.vec`) se descargan de su fuente oficial en el notebook `03`.

## Cómo reproducir

Los notebooks están pensados para **Google Colab** y guardan sus archivos intermedios en
`Mi unidad/Proyecto1P_Grupo3` de Google Drive. Ejecutarlos **en orden**:

| Paso | Notebook | Entorno | Tiempo aprox. |
|---|---|---|---|
| 1 | `01_datos_exploracion.ipynb` | CPU o GPU | 25 min (CPU) / 15 min (GPU) |
| 2 | `02_replica_clasicos.ipynb` | CPU | 10 min |
| 3 | `03_replica_cnn.ipynb` | GPU T4 | 25 min |
| 4 | `04_replica_beto.ipynb` | GPU T4 (obligatoria) | 55 min |
| 5 | `05_nuestra_version.ipynb` | GPU T4 | 15 min |

Para cada notebook: *Entorno de ejecución → Cambiar tipo de entorno* (antes de ejecutar) → *Ejecutar todo*, y aceptar
el permiso de Google Drive. Los notebooks 04 y 05 guardan cada fold y, si Colab se desconecta, continúan donde quedaron.

**Semillas:** todas se fijan en 0 (Python, NumPy, TensorFlow con operaciones deterministas, PyTorch y Transformers).
Al volver a ejecutar los notebooks se obtienen los mismos resultados fold por fold.

## Ajustes respecto al código original

| Ajuste | Motivo |
|---|---|
| Datos desde la copia de Hugging Face | El enlace oficial no estaba disponible |
| `Tokenizer` de Keras reimplementado con `Counter` | Keras 3 eliminó esa clase; mismo criterio de orden |
| `Embedding(weights=...)` → `embeddings_initializer=Constant(...)` | Cambio de API en Keras 3; equivalente |
| `warmup_ratio=0.06` → número de pasos equivalente | `transformers` v5 eliminó `warmup_ratio` |
| Vectores FastText buscados directamente por lema | Lematizar todo FastText tomaría horas |
| Predicción de BETO por lotes de 64 | Evitar falta de memoria en la GPU; no cambia el resultado |
| Marcador para el tweet que queda vacío (#4384) en el notebook 05 | La LSTM en GPU no admite secuencias sin elementos |

## Referencias

- Camacho Vázquez, L. A., con Camacho Vázquez, V. A., Orantes Jiménez, S. D. y Sidorov, G. (2026). *Emotion detection
  in short texts using deep learning and decision threshold optimization with differential evolution: Reproducibility
  Package* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.22148550
- Mohammad, S. M., Bravo-Marquez, F., Salameh, M. y Kiritchenko, S. (2018). SemEval-2018 Task 1: Affect in tweets.
  *Proceedings of SemEval-2018*, 1–17.
- Cañete, J. et al. (2020). Spanish pre-trained BERT model and evaluation data. *PML4DC Workshop, ICLR 2020*.
- Bojanowski, P. et al. (2017). Enriching word vectors with subword information. *TACL*, 5, 135–146.

El código de este repositorio es de uso académico. Los datos de SemEval-2018 y el código de Zenodo pertenecen a sus
respectivos autores y se rigen por sus licencias.
