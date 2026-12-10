"""Modelos comparados. Todos exponen ajustar(prep) y predecir(prep, t_ini, t_fin),
que devuelve los 21 cuantiles normalizados de las 6 variables monitoreadas."""
from .arima import ARIMA
from .chronos2 import Chronos2
from .deepar import DeepAR
from .reglas import Reglas
from .tft import TFT

MODELOS = {"arima": ARIMA, "deepar": DeepAR, "tft": TFT, "chronos2": Chronos2, "reglas": Reglas}
PRINCIPALES = ["chronos2", "deepar", "tft"]  # se contrastan contra ARIMA
