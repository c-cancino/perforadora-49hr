"""Chronos-2 (biblioteca chronos-forecasting, punto de control amazon/chronos-2).

Se carga el modelo preentrenado y se ajusta (fine-tuning) con el tramo de
entrenamiento. Recibe las seis variables monitoreadas como una serie
multivariada y las cuatro covariables como covariables observadas en el pasado,
y entrega directamente los 21 cuantiles.
"""
from __future__ import annotations

import tempfile

import numpy as np

from ..datos import CUANTILES, Preparado
from ..simulador import COVARIABLES

CHECKPOINT = "amazon/chronos-2"


def entrada(prep: Preparado, a: int, t: int) -> dict:
    """Historia de los arranques a..t-1 en el formato de Chronos-2."""
    return {
        "target": prep.X[a:t, prep.idx_mon].T.astype(np.float32),
        "past_covariates": {v: prep.X[a:t, i].astype(np.float32)
                            for v, i in zip(COVARIABLES, prep.idx_cov)},
    }


class Chronos2:
    nombre = "chronos2"

    def __init__(self, config: dict, semilla: int = 0):
        self.cfg = config
        self.semilla = semilla

    def ajustar(self, prep: Preparado):
        import torch
        from chronos import BaseChronosPipeline
        from transformers import set_seed
        set_seed(self.semilla)
        c = self.cfg
        base = BaseChronosPipeline.from_pretrained(
            CHECKPOINT, device_map="cuda" if torch.cuda.is_available() else "cpu")
        if int(c["pasos"]) == 0:
            self.pipeline = base  # sin ajuste fino (solo para diagnóstico)
            return self
        with tempfile.TemporaryDirectory() as tmp:
            self.pipeline = base.fit(
                inputs=[entrada(prep, 0, prep.i_val)], prediction_length=1,
                context_length=int(c["contexto"]), learning_rate=float(c["lr"]),
                num_steps=int(c["pasos"]), batch_size=int(c["batch_size"]),
                finetune_mode=c.get("modo", "full"), output_dir=tmp,
                seed=self.semilla, report_to="none", disable_tqdm=True,
            )
        return self

    def predecir(self, prep: Preparado, t_ini: int, t_fin: int) -> np.ndarray:
        C = int(self.cfg["contexto"])
        entradas = [entrada(prep, max(0, t - C), t) for t in range(t_ini, t_fin)]
        salida = np.empty((t_fin - t_ini, len(prep.idx_mon), len(CUANTILES)))
        lote = 256
        for a in range(0, len(entradas), lote):
            q, _ = self.pipeline.predict_quantiles(entradas[a:a + lote], prediction_length=1,
                                                   quantile_levels=[float(x) for x in CUANTILES])
            for i, qi in enumerate(q):
                salida[a + i] = qi.float().cpu().numpy()[:, 0, :]
        return salida

    def descripcion(self) -> dict:
        return dict(self.cfg)
