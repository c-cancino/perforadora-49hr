"""Instrumento de evaluación común a todos los modelos (sección 4.2.1).

Recibe solo los cuantiles pronosticados, las observaciones y la verdad de
referencia, por lo que trata a todos los modelos de la misma forma.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datos import CUANTILES, I_INF, I_SUP

VENTANA_POST_FALLA = 30  # arranques tras una falla cuyas alertas se informan aparte


# ---------------------------------------------------------------- alertas --
def excedencias(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """e[t, j] = 1 si y[t, j] queda fuera de [q_0,01 ; q_0,99]."""
    return ((y < q[:, :, I_INF]) | (y > q[:, :, I_SUP])).astype(int)


def alertas(e: np.ndarray) -> np.ndarray:
    """A_t = max_j e[t, j] * e[t-1, j] (persistencia de dos arranques en una misma variable).

    Para el primer arranque evaluado no hay excedencia previa conocida.
    """
    previo = np.vstack([np.zeros((1, e.shape[1]), dtype=int), e[:-1]])
    return (e * previo).max(axis=1)


# ---------------------------------------------------------------- conteo ---
def contar(A: np.ndarray, t0: int, episodios: pd.DataFrame, H: int,
           horas_inicio: np.ndarray, n_meses: int) -> tuple[dict, pd.DataFrame]:
    """Aplica las reglas de conteo sobre un tramo.

    A: alertas de los arranques t0 .. t0+len(A)-1 (el tramo evaluado).
    episodios: fallas con t_falla dentro del tramo (columnas t_falla, D, tipo).
    Devuelve las métricas agregadas y una tabla por falla.
    """
    n = len(A)
    t_abs = np.arange(t0, t0 + n)
    en_ventana = np.zeros(n, bool)
    es_falla = np.zeros(n, bool)
    temprana = np.zeros(n, bool)
    post = np.zeros(n, bool)
    filas = []
    for e in episodios.itertuples():
        tf = int(e.t_falla)
        ini_v = tf - H
        es_falla[tf - t0] = True
        sel = (t_abs >= ini_v) & (t_abs < tf)
        en_ventana |= sel
        temprana |= (t_abs >= tf - e.D) & (t_abs < ini_v)
        post |= (t_abs > tf) & (t_abs <= tf + VENTANA_POST_FALLA)
        idx = np.flatnonzero(sel & (A == 1))
        detectada = len(idx) > 0
        ta = int(t_abs[idx[0]]) if detectada else None
        filas.append({
            "t_falla": tf, "tipo": e.tipo, "D": int(e.D), "detectada": int(detectada),
            "anticipacion_arranques": (tf - ta) if detectada else np.nan,
            "anticipacion_horas": (horas_inicio[tf] - horas_inicio[ta]) if detectada else np.nan,
        })
    por_falla = pd.DataFrame(filas)
    sano = ~en_ventana & ~es_falla
    # Las alertas tempranas y posteriores a una falla son falsas alarmas que además se informan aparte.
    temprana &= sano
    post &= sano
    alerta = A == 1
    tp_alertas = int((alerta & en_ventana).sum())
    fa = int((alerta & sano).sum())
    total_alertas = tp_alertas + fa  # la alerta en el arranque de la falla no se cuenta
    n_f = len(por_falla)
    det = int(por_falla["detectada"].sum()) if n_f else 0
    sens = det / n_f if n_f else np.nan
    prec = tp_alertas / total_alertas if total_alertas else np.nan
    f1 = 2 * prec * sens / (prec + sens) if (total_alertas and det) else 0.0
    m = {
        "fallas": n_f, "detectadas": det, "falsos_negativos": n_f - det,
        "tasa_falsos_negativos": (n_f - det) / n_f if n_f else np.nan,
        "sensibilidad": sens, "precision": prec, "f1": f1,
        "arranques_sanos": int(sano.sum()), "falsas_alarmas": fa,
        "tasa_falsas_alarmas": fa / sano.sum(), "falsas_alarmas_por_mes": fa / n_meses,
        "alertas_tempranas": int((alerta & temprana).sum()),
        "alertas_post_falla": int((alerta & post).sum()),
        "anticipacion_media_arranques": por_falla["anticipacion_arranques"].mean() if det else np.nan,
        "anticipacion_media_horas": por_falla["anticipacion_horas"].mean() if det else np.nan,
    }
    return m, por_falla


# --------------------------------------------------- calidad del pronóstico --
def crps_cuantiles(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """CRPS aproximado como el doble del promedio de la pérdida por cuantiles
    en la grilla común de 21 niveles. y: (n, m); q: (n, m, 21). Devuelve (n, m)."""
    tau = CUANTILES[None, None, :]
    dif = y[:, :, None] - q
    perdida = np.maximum(tau * dif, (tau - 1) * dif)
    return 2 * perdida.mean(axis=2)


def calidad(y: np.ndarray, q: np.ndarray, mascara_sana: np.ndarray) -> pd.DataFrame:
    """CRPS, cobertura del intervalo del 98 % y nitidez por variable, en arranques sanos."""
    ys, qs = y[mascara_sana], q[mascara_sana]
    return pd.DataFrame({
        "crps": crps_cuantiles(ys, qs).mean(0),
        "cobertura_98": ((ys >= qs[:, :, I_INF]) & (ys <= qs[:, :, I_SUP])).mean(0),
        "nitidez_98": (qs[:, :, I_SUP] - qs[:, :, I_INF]).mean(0),
    })
