# 🏠 Agencia Inmobiliaria Inteligente
### Proyecto Final · Ironhack · 2025 · Koldo Zablaeta Aguirre

Sistema de predicción de precio y ocupación para alquileres turísticos en Europa, combinando Machine Learning con un chatbot de incidencias basado en RAG.

---

## 📋 Índice

1. [Descripción del Proyecto](#descripción-del-proyecto)
2. [Problemática](#problemática)
3. [Solución Propuesta](#solución-propuesta)
4. [Estructura del Repositorio](#estructura-del-repositorio)
5. [Dataset](#dataset)
6. [Pipeline 1 — App Propietario](#pipeline-1--app-propietario)
7. [Pipeline 2 — App Huésped](#pipeline-2--app-huésped)
8. [Instalación y Uso](#instalación-y-uso)
9. [Resultados](#resultados)
10. [Tecnologías](#tecnologías)

---

## 📌 Descripción del Proyecto

Este proyecto desarrolla un sistema inteligente para una agencia de alquileres turísticos que opera en París, Milán, Barcelona y Lisboa. El sistema tiene dos componentes principales:

- **App Propietario**: predice el precio óptimo de alquiler y el tipo de ocupación esperado para una propiedad, usando una Red Neuronal Artificial (ANN) y un modelo XGBoost.
- **App Huésped**: chatbot de incidencias que, ante un problema en el alojamiento (avería eléctrica, fuga de agua, cerradura), localiza y recomienda el profesional adecuado según ciudad y zona, usando un sistema RAG (Retrieval-Augmented Generation).

---

## 🔍 Problemática

El mercado de alquiler turístico en Europa crece un 12% anual, pero los propietarios enfrentan tres problemas clave:

- **Precio ineficiente**: sin modelo predictivo, fijan precios de forma intuitiva, perdiendo entre un 20% y 35% de ingresos potenciales.
- **Ocupación impredecible**: desconocen qué tipo de huésped atraerán ni cuánto tiempo permanecerá, dificultando la planificación.
- **Gestión de incidencias deficiente**: cuando surge un problema, el huésped no sabe a quién llamar, lo que genera malas reseñas y pérdida de clientes.

---

## 💡 Solución Propuesta

```
PIPELINE 1 — APP PROPIETARIO          PIPELINE 2 — APP HUÉSPED
─────────────────────────────         ────────────────────────────────
Dataset sintético (20.000 filas)      PDF servicios (120 profesionales)
         ↓                                      ↓
  Preprocesamiento                        Chunks de texto
         ↓                                      ↓
  ANN → precio_alquiler               Embeddings (Sentence-BERT)
         ↓                                      ↓
  XGBoost → ocupacion                 Índice vectorial FAISS
         ↓                                      ↓
  Predicción puntual                  GPT → respuesta en lenguaje natural
```

---

## 📁 Estructura del Repositorio

```
agencia-inmobiliaria-inteligente/
│
├── datos/
│   ├── datos_sinteticos_inmobiliaria.csv   # Dataset completo (20.000 filas)
│   ├── datos_sinteticos_inmobiliaria.xlsx  # Dataset en Excel (con resumen)
│   ├── datos_ann_precio.csv                # Dataset para entrenamiento ANN
│   ├── datos_xgboost_ocupacion.csv         # Dataset para entrenamiento XGBoost
│   └── servicios.pdf                       # Directorio de 120 profesionales
│
├── modelos/                                # Generados al ejecutar el pipeline
│   ├── ann_precio_final.keras
│   ├── xgboost_ocupacion_final.json
│   ├── scaler_X.pkl
│   └── scaler_y.pkl
│
├── plots/                                  # Generados al ejecutar el pipeline
│   ├── ann_curvas_entrenamiento.png
│   ├── ann_evaluacion.png
│   ├── xgboost_evaluacion.png
│   └── exploracion_dataset.png
│
├── Pipeline1_ANN + XGBOOST.ipynb           # Pipeline 1: ANN + XGBoost
├── pipeline2_huesped_RAG.ipynb             # Pipeline 2: RAG + Chatbot
                  
│
├── .env                                    # API Keys (NO subir a GitHub)
├── .gitignore
└── README.md
```

---

## 📊 Dataset

El dataset es sintético, generado con lógica económica realista para simular el mercado de alquileres turísticos en 4 ciudades europeas.

### Características

| Parámetro | Valor |
|---|---|
| Total de registros | 20.000 filas |
| Ciudades | PARIS · MILAN · BARCELONA · LISBOA |
| Registros por ciudad | 5.000 |
| Variables (features) | 13 columnas |

### Columnas

| Columna | Tipo | Descripción |
|---|---|---|
| ciudad | Texto | PARIS / MILAN / BARCELONA / LISBOA |
| habitaciones | Entero | 1 – 6 |
| banos | Entero | 1 – 4 |
| camas | Entero | 1 – 8 |
| tipo_vivienda | Texto | casa / departamento |
| piscina | 0/1 | Tiene piscina |
| garage | 0/1 | Tiene garage |
| cerca_playa | 0/1 | Cerca de playa |
| cerca_centro | 0/1 | Cerca del centro |
| cerca_transporte | 0/1 | Cerca de transporte |
| servicio_limpieza | 0/1 | Incluye limpieza |
| precio_alquiler | Decimal | Target ANN — precio en USD/mes |
| ocupacion | Texto | Target XGBoost — tipo de ocupación |

### Precios mínimos por ciudad

| Ciudad | Precio base | Precio medio |
|---|---|---|
| PARIS | 1.500 USD | ~3.200 USD |
| MILAN | 1.200 USD | ~2.900 USD |
| BARCELONA | 1.000 USD | ~2.700 USD |
| LISBOA | 800 USD | ~2.500 USD |

### Lógica de ocupación (80% determinista + 20% aleatorio)

```
camas ≥ 5  y  cerca_playa = 1  →  Mes Completo
camas ≥ 5  y  cerca_playa = 0  →  Quincena Completa
camas 3-4  y  cerca_playa = 1  →  Semana Completa
resto de casos                 →  Fin de Semana
```

El 20% restante tiene ocupación aleatoria para añadir ruido realista y evitar sobreajuste.

---

## 🧠 Pipeline 1 — App Propietario

**Archivo**: `Pipeline1_ANN + XGBOOST.ipynb`

### ANN — Predicción de Precio

Red Neuronal Artificial para predecir el precio de alquiler mensual (regresión).

**Arquitectura**:
```
Input(14) → Dense(128, ReLU) + BatchNorm + Dropout(0.2)
          → Dense(64,  ReLU) + BatchNorm + Dropout(0.2)
          → Dense(32,  ReLU)
          → Dense(1, Lineal)
```

**Configuración**:
- Optimizador: Adam (lr=0.001)
- Loss: MSE
- Épocas máximas: 150 con EarlyStopping (patience=15)
- Batch size: 256
- Regularización: L2 + Dropout 0.2

**Métricas obtenidas**:
- MAE: ~120 USD
- R²: ~0.93
- MAPE: ~4.5%

### XGBoost — Clasificación de Ocupación

Modelo de clasificación multiclase para predecir el tipo de ocupación (4 clases).

**Clases**:
- 0 → Fin de Semana
- 1 → Semana Completa
- 2 → Quincena Completa
- 3 → Mes Completo

**Hiperparámetros**:
- n_estimators: 300
- max_depth: 6
- learning_rate: 0.05
- subsample: 0.8
- objective: multi:softmax

**Métricas obtenidas**:
- Accuracy Train: ~86%
- Accuracy Test: ~85%

### Predicción puntual

El notebook incluye una función `predecir_propiedad()` que acepta los datos de una propiedad y devuelve:
- Precio estimado de alquiler (USD/mes)
- Tipo de ocupación esperado

**Ejemplo**:
```
Ciudad: PARIS | 3 hab | 2 baños | 4 camas | Departamento
Garage: Sí | Centro: Sí | Transporte: Sí | Limpieza: Sí

→ Precio estimado   : 3.129 USD/mes
→ Ocupación estimada: Fin de Semana
```

---

## 🤖 Pipeline 2 — App Huésped

**Archivo**: `pipeline2_huesped_RAG.ipynb`

Sistema RAG (Retrieval-Augmented Generation) que permite al huésped describir una incidencia en lenguaje natural y recibir los datos de contacto del profesional adecuado.

### Flujo del sistema

```
1. PDF servicios.pdf
        ↓
2. Extracción de 120 líneas (pdfplumber)
        ↓
3. Creación de chunks en lenguaje natural
        ↓
4. Embeddings semánticos (Sentence-BERT · all-MiniLM-L6-v2 · 384 dimensiones)
        ↓
5. Índice vectorial FAISS (IndexFlatL2)
        ↓
6. Pregunta del huésped → embedding → búsqueda Top-K
        ↓
7. GPT (gpt-4o-mini) genera respuesta con los datos de contacto
```

### Directorio de profesionales (servicios.pdf)

- **4 ciudades**: PARIS · MILAN · BARCELONA · LISBOA
- **5 zonas por ciudad**: Centro · Norte · Sur · Este · Oeste
- **3 servicios**: Electricista · Fontanero · Cerrajero
- **2 profesionales por combinación**
- **Total**: 120 profesionales

### Ejemplo de uso

```
Huésped: "Hay una fuga de agua en el baño, estoy en Lisboa zona Sur"

Chatbot: "Para tu incidencia en Lisboa (zona Sur), te recomiendo contactar
          con nuestro fontanero de confianza:
          Nombre   : Bruno Moreira
          Email    : bruno.moreira@mail.pt
          Teléfono : +351989012345"
```

---

## 🚀 Instalación y Uso

### Requisitos

```bash
pip install tensorflow-macos tensorflow-metal  # Mac Apple Silicon
# o
pip install tensorflow                          # Windows / Linux / Mac Intel

pip install xgboost scikit-learn pandas numpy matplotlib seaborn joblib
pip install pdfplumber sentence-transformers faiss-cpu openai python-dotenv
pip install streamlit plotly
```

### Configuración de la API Key

Crear un archivo `.env` en la raíz del proyecto:

```
OPENAI_API_KEY=sk-proj-XXXXXXXXXX
```

### Ejecución

**Pipeline 1 — Entrenar modelos**:
```bash
jupyter notebook Pipeline1_ANN + XGBOOST.ipynb
```
Ejecutar las celdas en orden (1 → 14).

**Pipeline 2 — Chatbot RAG**:
```bash
jupyter notebook pipeline2_huesped_RAG.ipynb
```
Ejecutar las celdas en orden (1 → 14).


### Archivos necesarios en la misma carpeta

```
datos_sinteticos_inmobiliaria.csv
servicios.pdf
.env  (con tu OPENAI_API_KEY)
```

---

## 📈 Resultados

### Pipeline 1

| Modelo | Tarea | Métrica principal | Resultado |
|---|---|---|---|
| ANN | Regresión precio | R² | ~0.93 |
| ANN | Regresión precio | MAE | ~120 USD |
| XGBoost | Clasificación ocupación | Accuracy | ~85% |

### Pipeline 2

El sistema RAG recupera correctamente el profesional adecuado según ciudad, zona y tipo de incidencia. Las pruebas realizadas incluyen:
- Electricista en París Centro
- Cerrajero en Barcelona Norte
- Fontanero en Lisboa Sur

---

## 🛠️ Tecnologías

| Categoría | Tecnología |
|---|---|
| Lenguaje | Python 3.12 |
| Deep Learning | TensorFlow / Keras |
| Gradient Boosting | XGBoost |
| Machine Learning | Scikit-learn |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Búsqueda vectorial | FAISS |
| Generación de texto | OpenAI GPT-4o-mini |
| Extracción PDF | pdfplumber |
| Datos | Pandas · NumPy |
| Visualización | Matplotlib · Seaborn · Plotly |
| App web | Streamlit |
| Seguridad | python-dotenv |
| Notebooks | Jupyter |

---

## ⚠️ Notas de Seguridad

- El archivo `.env` con la API Key de OpenAI **nunca debe subirse a GitHub**.
- El archivo `.gitignore` ya está configurado para excluirlo.
- Los modelos entrenados (`.keras`, `.json`, `.pkl`) pueden regenerarse ejecutando el Pipeline 1 desde cero.

---

## 👤 Autor

**Koldo Zablaeta Aguirre**
Proyecto Final · Ironhack Data Science Bootcamp · 2026
