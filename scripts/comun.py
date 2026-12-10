"""Utilidades comunes de los scripts."""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
DATOS = RAIZ / "datos"
RES = RAIZ / "resultados"
CFG_SIM = RAIZ / "configs" / "simulador.yaml"
