# Clasificador Inteligente de Imagenes de Ropa

Proyecto del modulo 8: Fundamentos de Deep Learning. Se entrena un modelo capaz de clasificar imagenes de prendas de vestir en 10 categorias usando el dataset Fashion-MNIST.

## Objetivo

Construir un prototipo funcional en Python que compare una red neuronal densa y una red neuronal convolutiva (CNN) para clasificar imagenes de ropa, evaluando su rendimiento con metricas claras y mostrando predicciones sobre imagenes cargadas manualmente.

## Tecnologias

- Python 
- PyTorch
- Pandas y NumPy
- Scikit-learn
- Matplotlib
- Pillow

## Dataset

Se utiliza Fashion-MNIST, un dataset de 70,000 imagenes en escala de grises de 28x28 pixeles, repartidas en 10 categorias de prendas de vestir.

El dataset se puede descargar desde [Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist) y debe colocarse en una carpeta `data/` en formato CSV:

- `data/fashion-mnist_train.csv` (60,000 muestras)
- `data/fashion-mnist_test.csv` (10,000 muestras)

El script `entrenar_modelos.py` separa automaticamente el archivo de entrenamiento en:

- 54,000 muestras para entrenamiento
- 6,000 muestras para validacion

El conjunto de prueba queda reservado solo para la evaluacion final.

## Modelos implementados

### Red neuronal densa

Se usa como linea base. Recibe la imagen aplanada en 784 valores y pasa por capas totalmente conectadas.

Arquitectura:

- `784 -> 256 (ReLU, Dropout 0.3) -> 128 (ReLU, Dropout 0.2) -> 10`
- Funcion de perdida: `CrossEntropyLoss`
- Optimizador: `Adam` con weight decay

### Red neuronal convolutiva (CNN)

Es la opcion mas adecuada para imagenes porque conserva la estructura espacial y detecta patrones locales como bordes, formas y texturas.

Arquitectura:

- `Conv2d(1, 32, 3, padding=1) + ReLU + MaxPool(2)`
- `Conv2d(32, 64, 3, padding=1) + ReLU + MaxPool(2)`
- `Flatten -> Linear(3136, 128) + ReLU + Dropout(0.5) -> Linear(128, 10)`
- Funcion de perdida: `CrossEntropyLoss`
- Optimizador: `Adam` con weight decay

## Criterio de entrenamiento

Ambos modelos se entrenan con un conjunto de validacion. Durante el entrenamiento se guarda automaticamente la mejor epoch segun `val_accuracy`, y solo esa version del modelo se evalua sobre el conjunto de prueba.

Flujo:

- `train` para ajustar pesos
- `validacion` para elegir la mejor epoch
- `test` para medir el rendimiento final

## Resultados

| Modelo | Mejor epoch | Val. Accuracy | Test Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Densa | 15 | 0.8880 | 0.8909 | 0.8899 | 0.8909 | 0.8896 |
| CNN | 15 | 0.9218 | 0.9236 | 0.9237 | 0.9236 | 0.9227 |

La CNN supera a la red densa tanto en validacion como en prueba. Si se vuelve a ejecutar `entrenar_modelos.py`, estos valores se regeneran en `reportes/comparacion_modelos.csv` y `reportes/resumen_proyecto.md`.

## Por que PyTorch

- Tiene una sintaxis clara para explicar el flujo de entrenamiento paso a paso.
- Permite construir y comparar modelos de forma directa.
- Es una herramienta muy usada en proyectos reales de vision por computador.

## Estructura del proyecto

```text
Proyecto modulo #8 v2/
|-- data/                              # Dataset Fashion-MNIST en CSV e IDX
|-- imagenes_manuales/                 # PNG de ejemplo para prediccion
|-- reportes/
|   |-- graficos/                      # Graficos de entrenamiento y confusion
|   |-- comparacion_modelos.csv        # Tabla comparativa de metricas
|   |-- resumen_proyecto.md            # Resumen generado automaticamente
|   |-- densa_metricas.json            # Metricas del modelo denso
|   |-- cnn_metricas.json              # Metricas de la CNN
|-- artifacts/
|   |-- models/                        # Pesos entrenados (.pth)
|-- modelos.py                         # Definicion compartida de arquitecturas
|-- leccion1_clasificador_binario.py   # Leccion 1: clasificacion binaria
|-- entrenar_modelos.py                # Lecciones 2-4: entrenamiento completo
|-- predecir_imagen.py                 # Prediccion sobre imagenes manuales
|-- README.md
```

## Como ejecutar

Librerias necesarias: PyTorch, pandas, NumPy, scikit-learn, matplotlib y Pillow.

### 1. Leccion 1: clasificacion binaria

```bash
python leccion1_clasificador_binario.py
```

Entrena una red densa simple que distingue entre camisetas y pantalones. Sirve para entender los componentes de una red neuronal: capas, pesos, funciones de activacion y de perdida.

### 2. Lecciones 2, 3 y 4: entrenamiento completo

```bash
python entrenar_modelos.py
```

Entrena ambos modelos, usa validacion para seleccionar la mejor epoch, genera metricas, graficos de historial, matrices de confusion, reportes comparativos y exporta 10 imagenes de ejemplo en `imagenes_manuales/`.

### 3. Prediccion sobre imagenes manuales

```bash
python predecir_imagen.py imagenes_manuales/sample_01_tshirt.png
python predecir_imagen.py imagenes_manuales/sample_01_tshirt.png --modelo densa
```

Esos archivos se generan automaticamente al terminar `entrenar_modelos.py`. Por defecto, `predecir_imagen.py` usa la CNN.

## Archivos de salida

Despues de ejecutar `entrenar_modelos.py` se generan o actualizan:

- `reportes/comparacion_modelos.csv`
- `reportes/resumen_proyecto.md`
- `reportes/densa_metricas.json`
- `reportes/cnn_metricas.json`
- `reportes/graficos/densa_historial.png`
- `reportes/graficos/cnn_historial.png`
- `reportes/graficos/densa_confusion.png`
- `reportes/graficos/cnn_confusion.png`
- `artifacts/models/modelo_densa.pth`
- `artifacts/models/modelo_cnn.pth`
- `imagenes_manuales/sample_01_tshirt.png` hasta `sample_10_boot.png`

## Relacion con las lecciones del modulo

### Leccion 1: La red neuronal artificial

- Se definio la arquitectura de una red neuronal densa.
- Se implemento un clasificador binario simple.
- Se identificaron capas, pesos, funciones de activacion y de perdida.

### Leccion 2: Deep Learning

- Se justifico la eleccion de la CNN sobre la red densa para este problema.
- Se selecciono PyTorch como framework de desarrollo.
- Se incorporo un flujo de entrenamiento con validacion.

### Leccion 3: Implementacion de redes neuronales en Python

- Se implemento un modelo funcional para clasificar las 10 clases de Fashion-MNIST.
- Se entreno y valido el modelo usando hiperparametros simples.
- Se aplico Dropout y weight decay como tecnicas de regularizacion.

### Leccion 4: Redes neuronales convolutivas

- Se rediseno la arquitectura usando CNN.
- Se evaluaron y compararon los resultados con el modelo denso.
- Se generaron predicciones visuales sobre imagenes externas.
