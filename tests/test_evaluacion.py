"""Pruebas del instrumento de medición con secuencias construidas a mano (sección 4.2.2)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perforadora.datos import CUANTILES
from perforadora.estadistica import holm, mcnemar_exacta
from perforadora.evaluacion import alertas, calidad, contar, crps_cuantiles, excedencias


def test_alerta_requiere_dos_arranques_en_la_misma_variable():
    e = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 0]])
    assert alertas(e).tolist() == [0, 0, 0, 1, 0]


def test_excedencia_fuera_del_intervalo_98():
    q = np.tile(np.linspace(-1, 1, 21), (3, 1, 1))  # q_0,01 = -1, q_0,99 = 1
    y = np.array([[0.0], [1.5], [-1.0]])
    assert excedencias(y, q).ravel().tolist() == [0, 1, 0]


def test_seis_casos_de_la_figura_de_conteo():
    """Falla en t=60 con deriva D=25 y H=10 (ventana 50..59). Alertas:
    1: t=10 (sana)      -> falsa alarma
    2: t=40 (deriva antes de la ventana) -> falsa alarma y alerta temprana
    3: t=52 (primera en la ventana)       -> detección, anticipación 8
    4: t=57 (otra en la ventana)          -> suma a la precisión
    5: t=60 (arranque de la falla)        -> no se cuenta
    6: t=65 (posterior a la falla)        -> falsa alarma y alerta post falla
    """
    A = np.zeros(100, int)
    A[[10, 40, 52, 57, 60, 65]] = 1
    ep = pd.DataFrame({"t_falla": [60], "tipo": ["F1"], "D": [25]})
    horas = np.arange(100) * 2.0
    m, pf = contar(A, 0, ep, 10, horas, n_meses=2)
    assert m["detectadas"] == 1 and m["falsos_negativos"] == 0
    assert m["falsas_alarmas"] == 3
    assert m["alertas_tempranas"] == 1 and m["alertas_post_falla"] == 1
    assert m["precision"] == pytest.approx(2 / 5)
    assert m["arranques_sanos"] == 100 - 10 - 1
    assert pf.anticipacion_arranques.iloc[0] == 8
    assert pf.anticipacion_horas.iloc[0] == 16.0
    assert m["falsas_alarmas_por_mes"] == 1.5


def test_falso_negativo_si_no_hay_alerta_en_la_ventana():
    A = np.zeros(100, int)
    A[[45, 60]] = 1  # una antes de la ventana y otra en la falla
    ep = pd.DataFrame({"t_falla": [60], "tipo": ["F2"], "D": [20]})
    m, pf = contar(A, 0, ep, 10, np.arange(100.0), 2)
    assert m["falsos_negativos"] == 1 and m["tasa_falsos_negativos"] == 1.0
    assert np.isnan(pf.anticipacion_arranques.iloc[0])


def test_el_horizonte_cambia_que_alertas_cuentan():
    A = np.zeros(100, int)
    A[45] = 1  # 15 arranques antes de la falla
    ep = pd.DataFrame({"t_falla": [60], "tipo": ["F3"], "D": [30]})
    assert contar(A, 0, ep, 10, np.arange(100.0), 2)[0]["detectadas"] == 0
    assert contar(A, 0, ep, 20, np.arange(100.0), 2)[0]["detectadas"] == 1


def test_crps_cuantiles_se_acerca_al_crps_exacto_de_la_normal():
    """Contraste con la expresión exacta del CRPS de la normal (properscoring)."""
    ps = pytest.importorskip("properscoring")
    rng = np.random.default_rng(0)
    mu, sd = rng.normal(0, 1, 500), rng.uniform(0.5, 2, 500)
    y = rng.normal(mu, sd)
    q = mu[:, None] + sd[:, None] * norm.ppf(CUANTILES)[None, :]
    aprox = crps_cuantiles(y[:, None], q[:, None, :]).mean()
    exacto = ps.crps_gaussian(y, mu, sd).mean()
    assert abs(aprox - exacto) / exacto < 0.10


def test_cobertura_calibrada():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(20000, 1))
    q = np.tile(norm.ppf(CUANTILES), (20000, 1, 1))
    c = calidad(y, q, np.ones(20000, bool))
    assert c.cobertura_98.iloc[0] == pytest.approx(0.98, abs=0.005)


def test_mcnemar_y_holm():
    a = np.array([1] * 10 + [0] * 5)
    b = np.array([0] * 10 + [0] * 5)
    r = mcnemar_exacta(a, b)
    assert r["solo_modelo"] == 10 and r["solo_arima"] == 0
    assert r["p_valor"] == pytest.approx(2 * 0.5 ** 10)
    h = holm([0.01, 0.04, 0.03])
    assert [x["p_holm"] for x in h] == pytest.approx([0.03, 0.06, 0.06])
