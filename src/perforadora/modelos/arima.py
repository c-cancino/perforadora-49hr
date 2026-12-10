"""ARIMA univariado (línea base): un modelo por variable monitoreada.

Los órdenes (p, d, q) se eligen por AIC con el tramo de entrenamiento. Después
los parámetros quedan fijos y se obtiene, para cada arranque t, el pronóstico a
un paso con la historia hasta t-1 y su distribución normal.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..datos import CUANTILES, Preparado


class ARIMA:
    nombre = "arima"

    def __init__(self, config: dict, semilla: int = 0):
        self.cfg = config
        self.resultados = []
        self.ordenes = []

    def _ajustar_una(self, y):
        mejor = (np.inf, None, None)
        for p, d, q in itertools.product(range(self.cfg["p_max"] + 1),
                                         range(self.cfg["d_max"] + 1),
                                         range(self.cfg["q_max"] + 1)):
            tendencia = "c" if d == 0 else "n"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = SARIMAX(y, order=(p, d, q), trend=tendencia).fit(disp=False)
                except Exception:
                    continue
            if np.isfinite(res.aic) and res.aic < mejor[0]:
                mejor = (res.aic, (p, d, q), res)
        return mejor[1], mejor[2]

    def ajustar(self, prep: Preparado):
        ent = prep.X[:prep.i_val]
        for j in prep.idx_mon:
            orden, res = self._ajustar_una(ent[:, j])
            self.ordenes.append(orden)
            self.resultados.append(res)
        return self

    def predecir(self, prep: Preparado, t_ini: int, t_fin: int) -> np.ndarray:
        """Cuantiles (t_fin - t_ini, 6, 21) normalizados."""
        z = norm.ppf(CUANTILES)
        salida = np.empty((t_fin - t_ini, len(prep.idx_mon), len(CUANTILES)))
        for k, (j, res) in enumerate(zip(prep.idx_mon, self.resultados)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                aplicado = res.apply(prep.X[:t_fin, j])  # mismos parámetros, sin reajustar
                pred = aplicado.get_prediction(start=t_ini, end=t_fin - 1)
            media = np.asarray(pred.predicted_mean)
            sd = np.sqrt(np.asarray(pred.var_pred_mean))
            salida[:, k, :] = media[:, None] + sd[:, None] * z[None, :]
        return salida

    def descripcion(self) -> dict:
        return {"ordenes": [list(o) for o in self.ordenes]}
