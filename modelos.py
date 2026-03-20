# Modelos y metadatos compartidos del proyecto Fashion-MNIST.

import torch.nn as nn


nombres_clases = [
    "Camiseta",
    "Pantalon",
    "Sueter",
    "Vestido",
    "Abrigo",
    "Sandalia",
    "Camisa",
    "Zapatilla",
    "Bolso",
    "Bota",
]

nombres_archivo_clases = [
    "tshirt",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "boot",
]


class RedDensa(nn.Module):
    # Red neuronal densa para clasificacion multiclase.

    def __init__(self):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.red(x)


class RedCNN(nn.Module):
    # Red neuronal convolutiva para clasificacion de imagenes.

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.clasificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.clasificador(x)


# Devuelve una instancia del modelo solicitado
def crear_modelo(tipo_modelo):
    if tipo_modelo == "cnn":
        return RedCNN()
    if tipo_modelo == "densa":
        return RedDensa()
    raise ValueError(f"Tipo de modelo no soportado: {tipo_modelo}")
