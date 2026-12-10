"""Reproducibilidad del simulador: misma semilla, mismos datos."""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from perforadora.simulador import cargar_config, simular


def test_misma_semilla_mismos_datos():
    cfg = cargar_config(RAIZ / "configs" / "simulador.yaml")
    a, b = simular(cfg, 3), simular(cfg, 3)
    pd.testing.assert_frame_equal(a.datos, b.datos)


def test_semillas_distintas_datos_distintos():
    cfg = cargar_config(RAIZ / "configs" / "simulador.yaml")
    assert not simular(cfg, 1).datos.corriente_arranque.equals(simular(cfg, 2).datos.corriente_arranque)
