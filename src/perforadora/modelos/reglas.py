"""Reglas determinísticas (referencia complementaria).

Para cada variable monitoreada, la media y la desviación estándar de los
últimos W arranques definen el pronóstico del arranque t. Con ±2,33
desviaciones estándar (cuantiles 0,01 y 0,99 de la normal) se obtiene la misma
cobertura nominal del 98 % que los modelos; la persistencia la aplica el mismo
script de alertas que al resto.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..datos import CUANTILES, Preparado


class Reglas:
    nombre = "reglas"

    def __init__(self, config: dict, semilla: int = 0):
        self.W = int(config["W"])

    def ajustar(self, prep: Preparado):
        return self  # no tiene parámetros que aprender

    def predecir(self, prep: Preparado, t_ini: int, t_fin: int) -> np.ndarray:
        z = norm.ppf(CUANTILES)
        Y = prep.X[:, prep.idx_mon]
        salida = np.empty((t_fin - t_ini, Y.shape[1], len(CUANTILES)))
        for i, t in enumerate(range(t_ini, t_fin)):
            ventana = Y[t - self.W:t]
            salida[i] = ventana.mean(0)[:, None] + ventana.std(0, ddof=1)[:, None] * z[None, :]
        return salida

    def descripcion(self) -> dict:
        return {"W": self.W}
