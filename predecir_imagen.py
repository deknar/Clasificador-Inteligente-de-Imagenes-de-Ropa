"""
predecir_imagen.py
Prediccion sobre imagenes cargadas manualmente

Carga un modelo entrenado y clasifica una imagen de ropa.
La imagen se redimensiona a 28x28 en escala de grises.

Uso:
  python predecir_imagen.py imagenes_manuales/sample_01_tshirt.png
  python predecir_imagen.py imagenes_manuales/sample_01_tshirt.png --modelo densa
"""

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

from modelos import nombres_clases, crear_modelo


ruta_modelos = os.path.join(os.path.dirname(__file__), "artifacts", "models")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Abre una imagen, la convierte a escala de grises y la redimensiona a 28x28
def cargar_imagen(ruta_imagen):
    imagen = Image.open(ruta_imagen).convert("L")
    imagen = imagen.resize((28, 28))
    return np.array(imagen, dtype=np.float32) / 255.0


# Ejecuta la prediccion y devuelve clase, nombre y probabilidades
def predecir(modelo, pixeles, tipo_modelo):
    modelo.eval()
    with torch.no_grad():
        if tipo_modelo == "cnn":
            tensor = torch.tensor(pixeles).view(1, 1, 28, 28)
        else:
            tensor = torch.tensor(pixeles).view(1, 784)

        tensor = tensor.to(device)
        salida = modelo(tensor)
        probabilidades = torch.softmax(salida, dim=1).squeeze().cpu()
        clase = probabilidades.argmax().item()
        confianza = probabilidades[clase].item()

    return clase, nombres_clases[clase], confianza, probabilidades.tolist()


def main():
    parser = argparse.ArgumentParser(description="Predecir la categoria de una imagen de ropa")
    parser.add_argument("imagen", help="Ruta a la imagen (PNG, JPG, etc.)")
    parser.add_argument(
        "--modelo",
        choices=["cnn", "densa"],
        default="cnn",
        help="Modelo a usar: cnn (default) o densa",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.imagen):
        print(f"Error: no se encontro la imagen '{args.imagen}'")
        sys.exit(1)

    ruta_pesos = os.path.join(ruta_modelos, f"modelo_{args.modelo}.pth")
    if not os.path.isfile(ruta_pesos):
        print(f"Error: no se encontraron los pesos del modelo en '{ruta_pesos}'")
        print("Ejecuta primero 'python entrenar_modelos.py' para entrenar los modelos.")
        sys.exit(1)

    modelo = crear_modelo(args.modelo).to(device)
    estado = torch.load(ruta_pesos, map_location=device)
    modelo.load_state_dict(estado)

    pixeles = cargar_imagen(args.imagen)
    clase, nombre, confianza, probs = predecir(modelo, pixeles, args.modelo)

    print(f"Modelo cargado: {args.modelo.upper()}")
    print(f"Dispositivo: {device}")
    print(f"Imagen cargada: {args.imagen}")

    print("\nResultado:")
    print(f"  Categoria predicha: {nombre} (clase {clase})")
    print(f"  Confianza: {confianza:.2%}")

    print("\nTop 3 opciones:")
    indices_ordenados = sorted(range(len(nombres_clases)), key=lambda i: probs[i], reverse=True)
    for rank, idx in enumerate(indices_ordenados[:3], start=1):
        print(f"  {rank}. {nombres_clases[idx]:<12} - {probs[idx]:.2%}")


if __name__ == "__main__":
    main()
