"""Temporal Fusion Transformer (PyTorch Forecasting), entrenado desde cero.

Una serie por variable monitoreada (identificada como entrada estática). Las
diez variables del arranque entran como entradas observadas en el pasado, de
modo que el pronóstico de cada variable se condiciona en los valores pasados de
las demás. Se entrena con la pérdida por cuantiles en los 21 niveles de Chronos-2.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..datos import CUANTILES, Preparado
from ..simulador import MONITOREADAS, VARIABLES


def formato_largo(prep: Preparado, t_fin: int) -> pd.DataFrame:
    """Tabla larga: una fila por (variable monitoreada, arranque)."""
    base = pd.DataFrame(prep.X[:t_fin], columns=[f"x_{v}" for v in VARIABLES])
    base["time_idx"] = np.arange(t_fin)
    partes = []
    for k, j in enumerate(prep.idx_mon):
        d = base.copy()
        d["serie"] = MONITOREADAS[k]
        d["valor"] = prep.X[:t_fin, j]
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


def construir_dataset(prep: Preparado, contexto: int):
    """TimeSeriesDataSet del tramo de entrenamiento, sin reescalar (los datos ya vienen normalizados)."""
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import TorchNormalizer
    return TimeSeriesDataSet(
        formato_largo(prep, prep.i_val), time_idx="time_idx", target="valor", group_ids=["serie"],
        max_encoder_length=contexto, min_encoder_length=contexto,
        max_prediction_length=1, static_categoricals=["serie"],
        time_varying_unknown_reals=["valor"] + [f"x_{v}" for v in VARIABLES],
        target_normalizer=TorchNormalizer(method="identity", center=False),
        scalers={f"x_{v}": None for v in VARIABLES},
        add_relative_time_idx=False, add_target_scales=False, add_encoder_length=False,
    )


class TFT:
    nombre = "tft"

    def __init__(self, config: dict, semilla: int = 0):
        self.cfg = config
        self.semilla = semilla

    def ajustar(self, prep: Preparado):
        import lightning.pytorch as pl
        from pytorch_forecasting import TemporalFusionTransformer
        from pytorch_forecasting.metrics import QuantileLoss
        logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
        pl.seed_everything(self.semilla, workers=True)
        c = self.cfg
        self.dataset = construir_dataset(prep, int(c["contexto"]))
        cargador = self.dataset.to_dataloader(train=True, batch_size=int(c["batch_size"]), num_workers=0)
        self.modelo = TemporalFusionTransformer.from_dataset(
            self.dataset, learning_rate=float(c["lr"]), hidden_size=int(c["hidden_size"]),
            attention_head_size=int(c["heads"]), dropout=float(c["dropout"]),
            hidden_continuous_size=int(c["hidden_continuous_size"]),
            loss=QuantileLoss(quantiles=[float(q) for q in CUANTILES]),
            log_interval=-1,
        )
        self.trainer = pl.Trainer(max_epochs=int(c["epocas"]), accelerator="auto",
                                  gradient_clip_val=0.1, enable_progress_bar=False,
                                  logger=False, enable_checkpointing=False,
                                  enable_model_summary=False,
                                  limit_train_batches=int(c["lotes_por_epoca"]))
        self.trainer.fit(self.modelo, train_dataloaders=cargador)
        return self

    def predecir(self, prep: Preparado, t_ini: int, t_fin: int) -> np.ndarray:
        from pytorch_forecasting import TimeSeriesDataSet
        df = formato_largo(prep, t_fin)
        ds = TimeSeriesDataSet.from_dataset(self.dataset, df, min_prediction_idx=t_ini,
                                            predict=False, stop_randomization=True)
        pred = self.modelo.predict(ds.to_dataloader(train=False, batch_size=512, num_workers=0),
                                   mode="quantiles", return_index=True,
                                   trainer_kwargs={"accelerator": "auto", "logger": False,
                                                   "enable_progress_bar": False})
        q = pred.output.detach().cpu().numpy()[:, 0, :]  # (n, 21)
        idx = pred.index
        salida = np.full((t_fin - t_ini, len(prep.idx_mon), len(CUANTILES)), np.nan)
        k = idx["serie"].map({s: i for i, s in enumerate(MONITOREADAS)}).to_numpy()
        salida[idx["time_idx"].to_numpy() - t_ini, k] = q
        assert not np.isnan(salida).any(), "TFT no pronosticó todos los arranques"
        # La pérdida por cuantiles no impide que los cuantiles se crucen; se reordenan
        # (reordenamiento monótono de Chernozhukov et al., 2010), lo que no empeora el CRPS.
        return np.sort(salida, axis=2)

    def descripcion(self) -> dict:
        return dict(self.cfg)
