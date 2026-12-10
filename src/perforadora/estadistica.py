"""Contraste de la hipótesis (sección 4.3.2): McNemar, Holm y bootstrap por conjuntos."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def mcnemar_exacta(det_modelo: np.ndarray, det_ref: np.ndarray) -> dict:
    """Prueba de McNemar exacta (binomial sobre los pares discordantes).

    b: fallas que detecta el modelo y no la referencia; c: al revés.
    """
    det_modelo, det_ref = np.asarray(det_modelo, bool), np.asarray(det_ref, bool)
    b = int((det_modelo & ~det_ref).sum())
    c = int((~det_modelo & det_ref).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"solo_modelo": b, "solo_arima": c, "ambos": int((det_modelo & det_ref).sum()),
            "ninguno": int((~det_modelo & ~det_ref).sum()), "p_valor": float(p)}


def holm(p: list[float], alfa: float = 0.05) -> list[dict]:
    """Corrección de Holm: p ajustados y decisión con nivel global alfa."""
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - rango) * p[i]))
        ajust[i] = acumulado
    return [{"p_holm": float(a), "significativa": bool(a < alfa)} for a in ajust]


def bootstrap_conjuntos(tabla: pd.DataFrame, columna_a: str, columna_b: str,
                        n: int = 10_000, semilla: int = 0) -> dict:
    """IC 95 % de la diferencia de tasas de falsos negativos (a - b), remuestreando
    conjuntos de datos completos y no fallas individuales.

    tabla: una fila por falla, con columnas 'conjunto', columna_a y columna_b (1 = detectada).
    """
    rng = np.random.default_rng(semilla)
    grupos = {r: g for r, g in tabla.groupby("conjunto")}
    ids = np.array(list(grupos))
    fn_a = {r: (1 - g[columna_a]).sum() for r, g in grupos.items()}
    fn_b = {r: (1 - g[columna_b]).sum() for r, g in grupos.items()}
    tam = {r: len(g) for r, g in grupos.items()}
    difs = np.empty(n)
    for i in range(n):
        m = rng.choice(ids, size=len(ids), replace=True)
        total = sum(tam[r] for r in m)
        difs[i] = (sum(fn_a[r] for r in m) - sum(fn_b[r] for r in m)) / total
    obs = ((1 - tabla[columna_a]).sum() - (1 - tabla[columna_b]).sum()) / len(tabla)
    lo, hi = np.percentile(difs, [2.5, 97.5])
    return {"diferencia": float(obs), "ic95_inf": float(lo), "ic95_sup": float(hi)}


def bootstrap_media(valores: np.ndarray, n: int = 10_000, semilla: int = 0) -> tuple[float, float]:
    """IC 95 % bootstrap de la media de una métrica entre conjuntos."""
    v = np.asarray(valores, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(semilla)
    medias = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return float(lo), float(hi)
