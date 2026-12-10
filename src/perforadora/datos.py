"""Partición temporal y normalización (etapa E4)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulador import COVARIABLES, MONITOREADAS, VARIABLES

# Grilla común de 21 cuantiles: la de Chronos-2 (0,01; 0,05; 0,10; ...; 0,95; 0,99).
CUANTILES = np.array([0.01] + [round(0.05 * k, 2) for k in range(1, 20)] + [0.99])
I_INF, I_SUP = 0, len(CUANTILES) - 1  # cuantiles 0,01 y 0,99: intervalo del 98 %


@dataclass
class Preparado:
    """Matriz normalizada de un conjunto, con los índices de cada tramo."""
    X: np.ndarray            # (T, 10) en el orden de VARIABLES, normalizada
    media: np.ndarray        # (10,) ajustada solo con entrenamiento
    desv: np.ndarray         # (10,)
    i_val: int               # primer arranque de validación
    i_prueba: int            # primer arranque de prueba
    T: int

    @property
    def idx_mon(self) -> list[int]:
        return [VARIABLES.index(v) for v in MONITOREADAS]

    @property
    def idx_cov(self) -> list[int]:
        return [VARIABLES.index(v) for v in COVARIABLES]

    def a_original(self, q: np.ndarray) -> np.ndarray:
        """Lleva cuantiles (n, 6, k) de las monitoreadas a unidades originales."""
        m = self.media[self.idx_mon][None, :, None]
        s = self.desv[self.idx_mon][None, :, None]
        return q * s + m


def preparar(datos: pd.DataFrame, normalizacion: tuple | None = None) -> Preparado:
    """Normaliza con media y desviación del tramo de entrenamiento.

    `normalizacion` permite reutilizar los parámetros del escenario base en
    los escenarios de sensibilidad, que usan los modelos ya ajustados.
    """
    X = datos[VARIABLES].to_numpy(dtype=float)
    tramo = datos["tramo"].to_numpy()
    ent = tramo == "entrenamiento"
    if normalizacion is None:
        media, desv = X[ent].mean(0), X[ent].std(0)
    else:
        media, desv = normalizacion
    i_val = int(np.flatnonzero(tramo == "validacion")[0])
    i_prueba = int(np.flatnonzero(tramo == "prueba")[0])
    return Preparado((X - media) / desv, media, desv, i_val, i_prueba, len(X))
