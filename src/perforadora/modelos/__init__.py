"""Modelos comparados. Todos exponen ajustar(prep) y predecir(prep, t_ini, t_fin),
que devuelve los 21 cuantiles normalizados de las 6 variables monitoreadas."""
from .arima import ARIMA
from .chronos2 import Chronos2
from .deepar import DeepAR
from .reglas import Reglas
from .tft import TFT

MODELOS = {"arima": ARIMA, "deepar": DeepAR, "tft": TFT, "chronos2": Chronos2, "reglas": Reglas}
PRINCIPALES = ["chronos2", "deepar", "tft"]  # se contrastan contra ARIMA


def pronosticar(modelo, prep, t_ini: int, t_fin: int):
    """Cuantiles del modelo en unidades normalizadas, reordenados de menor a mayor.

    El reordenamiento es el mismo para todos los modelos y no cambia nada cuando
    los cuantiles ya vienen ordenados (ARIMA, reglas, DeepAR por muestreo).
    """
    import numpy as np
    return np.sort(modelo.predecir(prep, t_ini, t_fin), axis=2)
