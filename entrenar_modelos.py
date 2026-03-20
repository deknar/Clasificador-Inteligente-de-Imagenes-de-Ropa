# -----------------------------------------------------------------------------
# entrenar_modelos.py
# Lecciones 2, 3 y 4: Deep Learning, Implementacion y Redes Convolutivas
#
# Script principal del proyecto. Carga Fashion-MNIST desde CSV local,
# separa entrenamiento y validacion, entrena una red densa y una CNN,
# compara resultados sobre el conjunto de prueba y genera reportes.
# -----------------------------------------------------------------------------

import copy
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

from modelos import nombres_archivo_clases, nombres_clases, RedCNN, RedDensa

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ruta_base = os.path.dirname(__file__)
ruta_datos = os.path.join(ruta_base, "data")
ruta_reportes = os.path.join(ruta_base, "reportes")
ruta_graficos = os.path.join(ruta_reportes, "graficos")
ruta_modelos = os.path.join(ruta_base, "artifacts", "models")

archivo_train = os.path.join(ruta_datos, "fashion-mnist_train.csv")
archivo_test = os.path.join(ruta_datos, "fashion-mnist_test.csv")

epochs = 15
tasa_aprendizaje = 0.001
batch_size = 64
proporcion_validacion = 0.1
seed = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(seed)
np.random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


# Lee un CSV de Fashion-MNIST y devuelve pixeles normalizados y etiquetas
def cargar_csv(archivo_csv):
    df = pd.read_csv(archivo_csv)
    etiquetas = df["label"].values.astype(np.int64)
    pixeles = df.drop(columns=["label"]).values.astype(np.float32) / 255.0
    return pixeles, etiquetas


# Separa el entrenamiento original en subconjuntos de train y validacion
def dividir_entrenamiento_validacion(x_train, y_train, prop_val=proporcion_validacion, s=seed):
    rng = np.random.default_rng(s)
    indices = rng.permutation(len(x_train))
    corte = int(len(indices) * (1 - prop_val))
    idx_train = indices[:corte]
    idx_val = indices[corte:]
    return (
        x_train[idx_train],
        y_train[idx_train],
        x_train[idx_val],
        y_train[idx_val],
    )


# Crea DataLoaders para train, validacion y prueba
def crear_dataloaders(x_train, y_train, x_val, y_val, x_test, y_test, bs):
    train_flat = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
    val_flat = TensorDataset(torch.tensor(x_val), torch.tensor(y_val))
    test_flat = TensorDataset(torch.tensor(x_test), torch.tensor(y_test))

    train_img = TensorDataset(
        torch.tensor(x_train).view(-1, 1, 28, 28),
        torch.tensor(y_train),
    )
    val_img = TensorDataset(
        torch.tensor(x_val).view(-1, 1, 28, 28),
        torch.tensor(y_val),
    )
    test_img = TensorDataset(
        torch.tensor(x_test).view(-1, 1, 28, 28),
        torch.tensor(y_test),
    )

    return {
        "densa_train": DataLoader(train_flat, batch_size=bs, shuffle=True),
        "densa_val": DataLoader(val_flat, batch_size=bs, shuffle=False),
        "densa_test": DataLoader(test_flat, batch_size=bs, shuffle=False),
        "cnn_train": DataLoader(train_img, batch_size=bs, shuffle=True),
        "cnn_val": DataLoader(val_img, batch_size=bs, shuffle=False),
        "cnn_test": DataLoader(test_img, batch_size=bs, shuffle=False),
    }


def calcular_loss_accuracy(modelo, dataloader, criterio):
    # Calcula perdida promedio y accuracy para un DataLoader.
    modelo.eval()
    perdida_total = 0.0
    aciertos = 0
    total = 0

    with torch.no_grad():
        for lote_x, lote_y in dataloader:
            lote_x = lote_x.to(device)
            lote_y = lote_y.to(device)

            salida = modelo(lote_x)
            perdida = criterio(salida, lote_y)

            perdida_total += perdida.item() * lote_x.size(0)
            predicciones = salida.argmax(dim=1)
            aciertos += (predicciones == lote_y).sum().item()
            total += lote_y.size(0)

    return perdida_total / total, aciertos / total


def entrenar_modelo(modelo, dataloader_train, dataloader_val, criterio, optimizador, num_epochs):
    # Entrena el modelo y conserva la mejor version segun accuracy de validacion.
    historial = {
        "train_perdida": [],
        "train_accuracy": [],
        "val_perdida": [],
        "val_accuracy": [],
    }

    mejor_estado = copy.deepcopy(modelo.state_dict())
    mejor_val_accuracy = -1.0
    mejor_val_perdida = float("inf")
    mejor_epoch = 0

    for epoch in range(1, num_epochs + 1):
        modelo.train()
        perdida_total = 0.0
        aciertos = 0
        total = 0

        for lote_x, lote_y in dataloader_train:
            lote_x = lote_x.to(device)
            lote_y = lote_y.to(device)

            salida = modelo(lote_x)
            perdida = criterio(salida, lote_y)

            optimizador.zero_grad()
            perdida.backward()
            optimizador.step()

            perdida_total += perdida.item() * lote_x.size(0)
            predicciones = salida.argmax(dim=1)
            aciertos += (predicciones == lote_y).sum().item()
            total += lote_y.size(0)

        train_perdida = perdida_total / total
        train_accuracy = aciertos / total
        val_perdida, val_accuracy = calcular_loss_accuracy(modelo, dataloader_val, criterio)

        historial["train_perdida"].append(train_perdida)
        historial["train_accuracy"].append(train_accuracy)
        historial["val_perdida"].append(val_perdida)
        historial["val_accuracy"].append(val_accuracy)

        if (
            val_accuracy > mejor_val_accuracy
            or (
                abs(val_accuracy - mejor_val_accuracy) < 1e-8
                and val_perdida < mejor_val_perdida
            )
        ):
            mejor_estado = copy.deepcopy(modelo.state_dict())
            mejor_val_accuracy = val_accuracy
            mejor_val_perdida = val_perdida
            mejor_epoch = epoch

        print(
            f"    Epoch {epoch:>2}/{num_epochs}"
            f" - Train Loss: {train_perdida:.4f}"
            f" - Train Acc: {train_accuracy:.4f}"
            f" - Val Loss: {val_perdida:.4f}"
            f" - Val Acc: {val_accuracy:.4f}"
        )

    modelo.load_state_dict(mejor_estado)
    print(
        f"    Mejor epoch segun validacion: {mejor_epoch}"
        f" - Val Accuracy: {mejor_val_accuracy:.4f}"
        f" - Val Loss: {mejor_val_perdida:.4f}"
    )

    return historial, {
        "mejor_epoch": mejor_epoch,
        "val_accuracy": round(mejor_val_accuracy, 4),
        "val_perdida": round(mejor_val_perdida, 4),
    }


def evaluar_modelo(modelo, dataloader):
    # Evalua el modelo y devuelve las predicciones y las etiquetas reales.
    modelo.eval()
    todas_pred = []
    todas_real = []

    with torch.no_grad():
        for lote_x, lote_y in dataloader:
            lote_x = lote_x.to(device)
            salida = modelo(lote_x)
            pred = salida.argmax(dim=1).cpu()
            todas_pred.extend(pred.tolist())
            todas_real.extend(lote_y.tolist())

    return todas_real, todas_pred


def calcular_metricas(reales, predicciones):
    # Calcula accuracy, precision, recall y F1 ponderados.
    return {
        "accuracy": round(accuracy_score(reales, predicciones), 4),
        "precision": round(
            precision_score(reales, predicciones, average="weighted", zero_division=0),
            4,
        ),
        "recall": round(
            recall_score(reales, predicciones, average="weighted", zero_division=0),
            4,
        ),
        "f1": round(f1_score(reales, predicciones, average="weighted", zero_division=0), 4),
    }


def graficar_historial(historial, nombre_modelo, ruta_salida):
    # Genera graficos de train/validacion para perdida y accuracy.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    rango_epochs = range(1, len(historial["train_perdida"]) + 1)

    ax1.plot(rango_epochs, historial["train_perdida"], "o-", color="#1f77b4", label="Train")
    ax1.plot(rango_epochs, historial["val_perdida"], "o--", color="#ff7f0e", label="Validacion")
    ax1.set_title(f"{nombre_modelo} - Perdida")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Perdida")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(rango_epochs, historial["train_accuracy"], "o-", color="#2ca02c", label="Train")
    ax2.plot(rango_epochs, historial["val_accuracy"], "o--", color="#d62728", label="Validacion")
    ax2.set_title(f"{nombre_modelo} - Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150)
    plt.close()
    print(f"    Grafico guardado en: {ruta_salida}")


def graficar_confusion(reales, predicciones, nombre_modelo, ruta_salida):
    # Genera la matriz de confusion como imagen.
    cm = confusion_matrix(reales, predicciones)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(nombres_clases)))
    ax.set_yticks(range(len(nombres_clases)))
    ax.set_xticklabels(nombres_clases, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(nombres_clases, fontsize=8)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_title(f"{nombre_modelo} - Matriz de confusion")

    for i in range(len(nombres_clases)):
        for j in range(len(nombres_clases)):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=7)

    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150)
    plt.close()
    print(f"    Matriz de confusion guardada en: {ruta_salida}")


def guardar_metricas_json(metricas, ruta):
    # Guarda las metricas en formato JSON.
    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, indent=2, ensure_ascii=False)


def guardar_comparacion_csv(resultados, ruta):
    # Guarda la tabla comparativa como CSV.
    df = pd.DataFrame(resultados)
    columnas = ["modelo", "mejor_epoch", "val_accuracy", "accuracy", "precision", "recall", "f1"]
    df = df[columnas]
    df.to_csv(ruta, index=False)
    print(f"  Comparacion guardada en: {ruta}")


def guardar_resumen_md(resultados, ruta):
    # Genera un resumen en Markdown con los resultados del entrenamiento.
    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write("# Resumen del entrenamiento\n\n")
        archivo.write(
            "Los modelos se seleccionaron segun su mejor accuracy de validacion y "
            "luego se evaluaron una sola vez sobre el conjunto de prueba.\n\n"
        )
        archivo.write("## Comparacion de modelos\n\n")
        archivo.write("| Modelo | Mejor epoch | Val. Accuracy | Test Accuracy | Precision | Recall | F1 |\n")
        archivo.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for resultado in resultados:
            archivo.write(
                f"| {resultado['modelo']} | {resultado['mejor_epoch']} | "
                f"{resultado['val_accuracy']} | {resultado['accuracy']} | "
                f"{resultado['precision']} | {resultado['recall']} | {resultado['f1']} |\n"
            )
        archivo.write("\n## Conclusiones\n\n")
        archivo.write("- La red densa funciona como una buena base inicial.\n")
        archivo.write("- La CNN obtiene mejor resultado porque conserva la estructura espacial.\n")
        archivo.write("- Se uso un conjunto de validacion para elegir la mejor epoch.\n")
        archivo.write("- El conjunto de prueba se reservo solo para la evaluacion final.\n")
    print(f"  Resumen guardado en: {ruta}")


def exportar_imagenes_ejemplo(x_test, y_test):
    # Exporta una imagen deterministica por clase para probar predicciones.
    ruta_imagenes = os.path.join(ruta_base, "imagenes_manuales")
    os.makedirs(ruta_imagenes, exist_ok=True)

    total_exportadas = 0
    for etiqueta, nombre_archivo in enumerate(nombres_archivo_clases):
        indices = np.where(y_test == etiqueta)[0]
        if len(indices) == 0:
            continue

        idx = int(indices[0])
        imagen = x_test[idx].reshape(28, 28)
        ruta_archivo = os.path.join(
            ruta_imagenes,
            f"sample_{etiqueta + 1:02d}_{nombre_archivo}.png",
        )
        plt.imsave(ruta_archivo, imagen, cmap="gray")
        total_exportadas += 1

    print(f"  {total_exportadas} imagenes de ejemplo exportadas en: {ruta_imagenes}")


def main():
    os.makedirs(ruta_reportes, exist_ok=True)
    os.makedirs(ruta_graficos, exist_ok=True)
    os.makedirs(ruta_modelos, exist_ok=True)

    print("=" * 68)
    print("  CLASIFICADOR INTELIGENTE DE IMAGENES DE ROPA")
    print("  Lecciones 2, 3 y 4: entrenamiento, validacion y comparacion")
    print("=" * 68)

    print("\nCargando dataset Fashion-MNIST desde CSV")
    x_train_total, y_train_total = cargar_csv(archivo_train)
    x_test, y_test = cargar_csv(archivo_test)
    x_train, y_train, x_val, y_val = dividir_entrenamiento_validacion(
        x_train_total,
        y_train_total,
    )

    print(f"  Train:       {len(x_train)} muestras")
    print(f"  Validacion:  {len(x_val)} muestras")
    print(f"  Prueba:      {len(x_test)} muestras")
    print(f"  Clases:      {len(nombres_clases)} ({', '.join(nombres_clases)})")
    print(f"  Dispositivo: {device}")

    loaders = crear_dataloaders(x_train, y_train, x_val, y_val, x_test, y_test, batch_size)
    criterio = nn.CrossEntropyLoss()
    resultados = []

    print("\n" + "-" * 68)
    print("  MODELO 1: Red Densa")
    print("-" * 68)

    modelo_densa = RedDensa().to(device)
    optimizador_densa = torch.optim.Adam(
        modelo_densa.parameters(),
        lr=tasa_aprendizaje,
        weight_decay=1e-4,
    )
    total_params_densa = sum(p.numel() for p in modelo_densa.parameters())
    print(f"  Parametros: {total_params_densa:,}")
    print("  Arquitectura: 784 -> 256 -> 128 -> 10")
    print("  Regularizacion: Dropout(0.3) + Dropout(0.2) + weight_decay\n")

    print("  Entrenando red densa")
    hist_densa, resumen_densa = entrenar_modelo(
        modelo_densa,
        loaders["densa_train"],
        loaders["densa_val"],
        criterio,
        optimizador_densa,
        epochs,
    )

    print("\n  Evaluando red densa en test")
    reales_densa, preds_densa = evaluar_modelo(modelo_densa, loaders["densa_test"])
    metricas_densa = calcular_metricas(reales_densa, preds_densa)
    metricas_densa.update(
        {
            "modelo": "Densa",
            "mejor_epoch": resumen_densa["mejor_epoch"],
            "val_accuracy": resumen_densa["val_accuracy"],
        }
    )
    resultados.append(metricas_densa)
    print(f"    Mejor epoch:  {resumen_densa['mejor_epoch']}")
    print(f"    Val Accuracy: {resumen_densa['val_accuracy']}")
    print(f"    Test Accuracy:{metricas_densa['accuracy']}")
    print(f"    Precision:    {metricas_densa['precision']}")
    print(f"    Recall:       {metricas_densa['recall']}")
    print(f"    F1:           {metricas_densa['f1']}")

    print("\n  Generando graficos (densa)")
    graficar_historial(
        hist_densa,
        "Red Densa",
        os.path.join(ruta_graficos, "densa_historial.png"),
    )
    graficar_confusion(
        reales_densa,
        preds_densa,
        "Red Densa",
        os.path.join(ruta_graficos, "densa_confusion.png"),
    )

    guardar_metricas_json(metricas_densa, os.path.join(ruta_reportes, "densa_metricas.json"))

    print("\n  Reporte por clase (densa):")
    print(
        classification_report(
            reales_densa,
            preds_densa,
            target_names=nombres_clases,
            zero_division=0,
            digits=4,
        )
    )

    torch.save(modelo_densa.state_dict(), os.path.join(ruta_modelos, "modelo_densa.pth"))

    print("\n" + "-" * 68)
    print("  MODELO 2: Red Neuronal Convolutiva (CNN)")
    print("-" * 68)

    modelo_cnn = RedCNN().to(device)
    optimizador_cnn = torch.optim.Adam(
        modelo_cnn.parameters(),
        lr=tasa_aprendizaje,
        weight_decay=1e-4,
    )
    total_params_cnn = sum(p.numel() for p in modelo_cnn.parameters())
    print(f"  Parametros: {total_params_cnn:,}")
    print("  Arquitectura: Conv(1->32) + Conv(32->64) + FC(3136->128->10)")
    print("  Regularizacion: Dropout(0.5) + weight_decay\n")

    print("  Entrenando CNN")
    hist_cnn, resumen_cnn = entrenar_modelo(
        modelo_cnn,
        loaders["cnn_train"],
        loaders["cnn_val"],
        criterio,
        optimizador_cnn,
        epochs,
    )

    print("\n  Evaluando CNN en test")
    reales_cnn, preds_cnn = evaluar_modelo(modelo_cnn, loaders["cnn_test"])
    metricas_cnn = calcular_metricas(reales_cnn, preds_cnn)
    metricas_cnn.update(
        {
            "modelo": "CNN",
            "mejor_epoch": resumen_cnn["mejor_epoch"],
            "val_accuracy": resumen_cnn["val_accuracy"],
        }
    )
    resultados.append(metricas_cnn)
    print(f"    Mejor epoch:  {resumen_cnn['mejor_epoch']}")
    print(f"    Val Accuracy: {resumen_cnn['val_accuracy']}")
    print(f"    Test Accuracy:{metricas_cnn['accuracy']}")
    print(f"    Precision:    {metricas_cnn['precision']}")
    print(f"    Recall:       {metricas_cnn['recall']}")
    print(f"    F1:           {metricas_cnn['f1']}")

    print("\n  Generando graficos (CNN)")
    graficar_historial(
        hist_cnn,
        "CNN",
        os.path.join(ruta_graficos, "cnn_historial.png"),
    )
    graficar_confusion(
        reales_cnn,
        preds_cnn,
        "CNN",
        os.path.join(ruta_graficos, "cnn_confusion.png"),
    )

    guardar_metricas_json(metricas_cnn, os.path.join(ruta_reportes, "cnn_metricas.json"))

    print("\n  Reporte por clase (CNN):")
    print(
        classification_report(
            reales_cnn,
            preds_cnn,
            target_names=nombres_clases,
            zero_division=0,
            digits=4,
        )
    )

    torch.save(modelo_cnn.state_dict(), os.path.join(ruta_modelos, "modelo_cnn.pth"))

    print("\n" + "=" * 68)
    print("  COMPARACION FINAL")
    print("=" * 68)
    print(
        f"\n  {'Modelo':<10} {'Epoch':>7} {'Val Acc':>10} {'Test Acc':>10} "
        f"{'Precision':>10} {'Recall':>10} {'F1':>10}"
    )
    print(f"  {'-' * 73}")
    for resultado in resultados:
        print(
            f"  {resultado['modelo']:<10} {resultado['mejor_epoch']:>7} "
            f"{resultado['val_accuracy']:>10} {resultado['accuracy']:>10} "
            f"{resultado['precision']:>10} {resultado['recall']:>10} "
            f"{resultado['f1']:>10}"
        )

    print("\n  Guardando reportes")
    guardar_comparacion_csv(resultados, os.path.join(ruta_reportes, "comparacion_modelos.csv"))
    guardar_resumen_md(resultados, os.path.join(ruta_reportes, "resumen_proyecto.md"))

    print("\n  Exportando imagenes de ejemplo")
    exportar_imagenes_ejemplo(x_test, y_test)

    print("\n  Proceso completado.")
    print("=" * 68)


if __name__ == "__main__":
    main()
