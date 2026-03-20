# Resumen del entrenamiento

Los modelos se seleccionaron segun su mejor accuracy de validacion y luego se evaluaron una sola vez sobre el conjunto de prueba.

## Comparacion de modelos

| Modelo | Mejor epoch | Val. Accuracy | Test Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Densa | 15 | 0.888 | 0.8909 | 0.8899 | 0.8909 | 0.8896 |
| CNN | 15 | 0.9218 | 0.9236 | 0.9237 | 0.9236 | 0.9227 |

## Conclusiones

- La red densa funciona como una buena base inicial.
- La CNN obtiene mejor resultado porque conserva la estructura espacial.
- Se uso un conjunto de validacion para elegir la mejor epoch.
- El conjunto de prueba se reservo solo para la evaluacion final.
