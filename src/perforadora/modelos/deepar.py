"""DeepAR (GluonTS, motor PyTorch), entrenado desde cero.

Modelo global: una serie por variable monitoreada, con parámetros compartidos y
la variable identificada como característica estática. Como el pronóstico es a
un paso, las demás variables rezagadas un arranque se conocen en el horizonte y
entran como covariables dinámicas (sección 4.1.2). Los cuantiles se obtienen de
las trayectorias muestreadas.
"""
from __future__ import annotations

import logging
import tempfile

import numpy as np
import pandas as pd

from ..datos import CUANTILES, Preparado

INICIO = pd.Period("2026-01-01 00:00", freq="h")  # marca de tiempo ficticia; no se usan rasgos de calendario


def covariables_rezagadas(prep: Preparado) -> np.ndarray:
    """X rezagada un arranque: fila t = valores del arranque t-1 (fila 0 = 0)."""
    L = np.zeros_like(prep.X)
    L[1:] = prep.X[:-1]
    return L


def entrada(prep: Preparado, k: int, t: int, L: np.ndarray, historia: int | None = None) -> dict:
    """Entrada de la variable monitoreada k con historia hasta t-1 y covariables hasta t.

    `historia` recorta los arranques más antiguos que el modelo no usa
    (contexto + rezagos), solo para ahorrar memoria al pronosticar.
    """
    j = prep.idx_mon[k]
    otras = [i for i in range(prep.X.shape[1]) if i != j]
    a = 0 if historia is None else max(0, t - historia)
    return {"start": INICIO, "target": prep.X[a:t, j].astype(np.float32),
            "feat_dynamic_real": L[a:t + 1, otras].T.astype(np.float32),
            "feat_static_cat": [k]}


class DeepAR:
    nombre = "deepar"

    def __init__(self, config: dict, semilla: int = 0):
        self.cfg = config
        self.semilla = semilla
        self.predictor = None

    def ajustar(self, prep: Preparado):
        import lightning.pytorch as pl
        from gluonts.torch.model.deepar import DeepAREstimator
        logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
        pl.seed_everything(self.semilla, workers=True)
        L = covariables_rezagadas(prep)
        # Entrenamiento: tramo de entrenamiento completo de cada variable.
        ent = []
        for k in range(len(prep.idx_mon)):
            e = entrada(prep, k, prep.i_val, L)
            e["feat_dynamic_real"] = e["feat_dynamic_real"][:, :prep.i_val]
            ent.append(e)
        c = self.cfg
        est = DeepAREstimator(
            freq="h", prediction_length=1, context_length=int(c["contexto"]),
            num_layers=int(c["num_layers"]), hidden_size=int(c["hidden_size"]),
            dropout_rate=float(c["dropout"]), lr=float(c["lr"]),
            num_feat_dynamic_real=prep.X.shape[1] - 1,
            num_feat_static_cat=1, cardinality=[len(prep.idx_mon)],
            scaling=False, lags_seq=list(range(1, 8)), time_features=[],
            num_parallel_samples=int(c["trayectorias"]), batch_size=int(c["batch_size"]),
            num_batches_per_epoch=int(c["lotes_por_epoca"]),
            trainer_kwargs={"max_epochs": int(c["epocas"]), "accelerator": "auto",
                            "enable_progress_bar": False, "logger": False,
                            "enable_model_summary": False,
                            "default_root_dir": tempfile.mkdtemp(prefix="deepar_"),
                            "deterministic": "warn"},
        )
        self.predictor = est.train(ent)
        return self

    def predecir(self, prep: Preparado, t_ini: int, t_fin: int) -> np.ndarray:
        L = covariables_rezagadas(prep)
        h = int(self.cfg["contexto"]) + 20
        ds = [entrada(prep, k, t, L, h) for t in range(t_ini, t_fin) for k in range(len(prep.idx_mon))]
        salida = np.empty((t_fin - t_ini, len(prep.idx_mon), len(CUANTILES)))
        for n, f in enumerate(self.predictor.predict(ds)):
            muestras = f.samples[:, 0]
            salida[n // len(prep.idx_mon), n % len(prep.idx_mon)] = np.quantile(muestras, CUANTILES)
        return salida

    def descripcion(self) -> dict:
        return dict(self.cfg)
