""" -----------------------------------------------------------------------------
leccion1_clasificador_binario.py
Leccion 1: Red Neuronal Artificial

Ejemplo de clasificacion binaria con una red neuronal densa.
Se toman solo dos clases de Fashion-MNIST (camiseta y pantalon) para
ilustrar los elementos basicos: capas, pesos, funciones de activacion
y funcion de perdida.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Configuracion general 

ruta_datos = os.path.join(os.path.dirname(__file__), "data")
archivo_train = os.path.join(ruta_datos, "fashion-mnist_train.csv")
archivo_test = os.path.join(ruta_datos, "fashion-mnist_test.csv")

# Clases que vamos a usar para la clasificacion binaria:
#   0 = T-shirt/top (camiseta)
#   1 = Trouser (pantalon)
clase_a = 0
clase_b = 1

epochs = 10
tasa_aprendizaje = 0.001
batch_size = 64
seed = 42

torch.manual_seed(seed)
np.random.seed(seed)


# Funciones auxiliares

# Lee el CSV y filtra solo las filas de las dos clases indicadas
# Las etiquetas se convierten a 0 y 1
def cargar_datos_binarios(archivo_csv, cls_a, cls_b):
    df = pd.read_csv(archivo_csv)
    df = df[df["label"].isin([cls_a, cls_b])].copy()

    etiquetas = df["label"].values
    # Convertimos la cls_a a 0 y la cls_b a 1
    etiquetas = (etiquetas == cls_b).astype(np.float32)

    pixeles = df.drop(columns=["label"]).values.astype(np.float32)
    # Normalizamos los pixeles al rango [0, 1]
    pixeles = pixeles / 255.0

    return pixeles, etiquetas


# Crea un DataLoader de PyTorch a partir de arrays de NumPy
def crear_dataloader(pixeles, etiquetas, bs, shuffle=True):
    tensor_x = torch.tensor(pixeles)
    tensor_y = torch.tensor(etiquetas).unsqueeze(1)  # columna para BCELoss
    dataset = TensorDataset(tensor_x, tensor_y)
    return DataLoader(dataset, batch_size=bs, shuffle=shuffle)


# Definicion del modelo

class RedBinaria(nn.Module):
    """Red neuronal densa para clasificacion binaria.

    Arquitectura:
        Entrada (784) -> Capa oculta 1 (128, ReLU) -> Capa oculta 2 (64, ReLU)
        -> Salida (1, Sigmoid)

    Se usa Sigmoid en la salida porque tenemos un problema de dos clases.
    La funcion de perdida sera BCELoss (Binary Cross-Entropy).
    """

    def __init__(self):
        super().__init__()
        # Capa 1: recibe 784 pixeles y produce 128 neuronas
        self.capa1 = nn.Linear(784, 128)
        # Capa 2: reduce de 128 a 64 neuronas
        self.capa2 = nn.Linear(128, 64)
        # Capa de salida: produce un unico valor entre 0 y 1
        self.salida = nn.Linear(64, 1)
        # Funciones de activacion
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.capa1(x))
        x = self.relu(self.capa2(x))
        x = self.sigmoid(self.salida(x))
        return x


# Entrenamiento

# Ejecuta el bucle de entrenamiento y muestra la perdida por epoch
def entrenar(modelo, dataloader, criterio, optimizador, num_epochs):
    modelo.train()
    for epoch in range(1, num_epochs + 1):
        perdida_total = 0.0
        for lote_x, lote_y in dataloader:
            # Paso hacia adelante
            prediccion = modelo(lote_x)
            perdida = criterio(prediccion, lote_y)

            # Paso hacia atras y actualizacion de pesos
            optimizador.zero_grad()
            perdida.backward()
            optimizador.step()

            perdida_total += perdida.item() * lote_x.size(0)

        perdida_promedio = perdida_total / len(dataloader.dataset)
        print(f"  Epoch {epoch:>2}/{num_epochs} - Perdida: {perdida_promedio:.4f}")


# Evaluacion

# Evalua el modelo sobre un conjunto de datos y devuelve las metricas
def evaluar(modelo, dataloader):
    modelo.eval()
    todas_pred = []
    todas_real = []

    with torch.no_grad():
        for lote_x, lote_y in dataloader:
            salida = modelo(lote_x)
            # Si la salida >= 0.5, predecimos clase 1; de lo contrario, clase 0
            pred = (salida >= 0.5).float()
            todas_pred.extend(pred.squeeze().tolist())
            todas_real.extend(lote_y.squeeze().tolist())

    acc = accuracy_score(todas_real, todas_pred)
    prec = precision_score(todas_real, todas_pred, zero_division=0)
    rec = recall_score(todas_real, todas_pred, zero_division=0)

    return acc, prec, rec


# Punto de entrada

def main():
    print("=" * 60)
    print("LECCION 1: Clasificacion binaria con red neuronal densa")
    print("=" * 60)
    print(f"\nClase A (0): T-shirt/top  |  Clase B (1): Trouser")
    print(f"Epochs: {epochs}  |  Learning rate: {tasa_aprendizaje}")
    print(f"Batch size: {batch_size}\n")

    # Carga de datos
    print("Cargando datos de entrenamiento")
    x_train, y_train = cargar_datos_binarios(archivo_train, clase_a, clase_b)
    print(f"  Muestras de entrenamiento: {len(x_train)}")

    print("Cargando datos de prueba")
    x_test, y_test = cargar_datos_binarios(archivo_test, clase_a, clase_b)
    print(f"  Muestras de prueba: {len(x_test)}\n")

    train_loader = crear_dataloader(x_train, y_train, batch_size, shuffle=True)
    test_loader = crear_dataloader(x_test, y_test, batch_size, shuffle=False)

    # Creacion del modelo, criterio de perdida y optimizador
    modelo = RedBinaria()
    criterio = nn.BCELoss()  # Binary Cross-Entropy
    optimizador = torch.optim.Adam(modelo.parameters(), lr=tasa_aprendizaje)

    # Resumen de la arquitectura
    print("Arquitectura del modelo:")
    print(modelo)
    total_params = sum(p.numel() for p in modelo.parameters())
    print(f"Total de parametros: {total_params:,}\n")

    # Entrenamiento
    print("Entrenando")
    entrenar(modelo, train_loader, criterio, optimizador, epochs)

    # Evaluacion
    print("\nEvaluando sobre el conjunto de prueba")
    acc, prec, rec = evaluar(modelo, test_loader)
    print(f"\n  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")

    # Resumen de los componentes de la red
    print("\n" + "-" * 60)
    print("Resumen de componentes de la red neuronal:")
    print(f"  Capas:                3 lineales (784->128, 128->64, 64->1)")
    print(f"  Activacion ocultas:   ReLU")
    print(f"  Activacion salida:    Sigmoid")
    print(f"  Funcion de perdida:   BCELoss (Binary Cross-Entropy)")
    print(f"  Optimizador:          Adam")
    print(f"  Pesos totales:        {total_params:,}")
    print("-" * 60)


if __name__ == "__main__":
    main()
