# Pymust_Pytorch

Implementación en **PyTorch** de MUST/pyMUST: cálculo del campo de presión espectral de un transductor de ultrasonido, con soporte para GPU.

Este proyecto está basado en [MUST/pyMUST](https://www.biomecardio.com/MUST/), el simulador de ultrasonido de código abierto desarrollado por Damien García (García, 2022). Implementa la integral de Rayleigh-Sommerfeld discretizada siguiendo ese trabajo.

> Estado: en desarrollo. Por ahora el repositorio incluye la discretización del transductor y el cálculo del campo de presión (`pfield`).

## ¿Qué incluye?

| Función | Descripción |
|---|---|
| `discretize_transducer` | Subdivide cada elemento del transductor en sub-elementos (criterio de λ_min/4) y devuelve sus coordenadas, el mapeo sub-elemento → elemento, el área ΔS y el término de fase de la lente de elevación. |
| `calculate_pfield` | Calcula el campo de presión espectral P(r, ω) con retardos, apodización, atenuación, factor de oblicuidad (bafle *soft* o *rigid*) y corrección de fase de la lente en elevación. Procesa los puntos de campo por lotes para controlar el uso de VRAM. |

## Requisitos

- Python 3.9 o superior
- PyTorch (con CUDA si quieres usar GPU)

```bash
pip install torch
```
