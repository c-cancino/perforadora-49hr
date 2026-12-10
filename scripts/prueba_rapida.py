"""Prueba de humo: ajusta cada modelo con un presupuesto mínimo y pronostica unos arranques."""
import sys
import time

import numpy as np

from comun import DATOS
from perforadora.datos import preparar
from perforadora.modelos import MODELOS
from perforadora.simulador import cargar_conjunto

datos, ep = cargar_conjunto(DATOS / "base", 1)
prep = preparar(datos)
mini = {
    "arima": {"p_max": 1, "d_max": 1, "q_max": 1},
    "reglas": {"W": 60},
    "deepar": {"contexto": 30, "hidden_size": 20, "num_layers": 1, "dropout": 0.1, "lr": 1e-3,
               "trayectorias": 200, "batch_size": 32, "lotes_por_epoca": 5, "epocas": 1},
    "tft": {"contexto": 30, "hidden_size": 16, "heads": 1, "hidden_continuous_size": 8, "dropout": 0.1,
            "lr": 1e-3, "batch_size": 32, "lotes_por_epoca": 5, "epocas": 1},
    "chronos2": {"contexto": 30, "lr": 1e-5, "pasos": 5, "batch_size": 16},
}
for nombre in sys.argv[1:] or mini:
    t = time.time()
    m = MODELOS[nombre](mini[nombre], semilla=1).ajustar(prep)
    q = m.predecir(prep, prep.i_val, prep.i_val + 20)
    assert q.shape == (20, 6, 21) and np.isfinite(q).all()
    print("cruce maximo de cuantiles:", float(np.clip(-np.diff(q, axis=2), 0, None).max()))
    y = prep.X[prep.i_val:prep.i_val + 20, prep.idx_mon]
    cob = ((y >= q[:, :, 0]) & (y <= q[:, :, -1])).mean()
    print(f"{nombre:9s} ok  {time.time() - t:6.1f}s  cobertura98={cob:.2f}  {q[0, 0, [0, 10, 20]].round(2)}")
