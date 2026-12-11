"""Utilidades comunes de los scripts.

La variable de entorno CORRIDA elige el conjunto de configuraciones y la carpeta
de resultados: sin definir = corrida 1 (configs/modelos, resultados/);
CORRIDA=v2 = corrida 2 con presupuesto de ajuste ampliado
(configs/corrida_v2/, resultados/corrida_v2/); CORRIDA=final = corrida final según
configs/corrida_final/regla.yaml. Ninguna corrida sobrescribe a otra.
"""
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
DATOS = RAIZ / "datos"
CFG_SIM = RAIZ / "configs" / "simulador.yaml"
CORRIDA = os.environ.get("CORRIDA", "")
if CORRIDA:
    RES = RAIZ / "resultados" / f"corrida_{CORRIDA}"
    CFG_MOD = RAIZ / "configs" / f"corrida_{CORRIDA}"
    CFG_EXP = CFG_MOD / "experimento.yaml"
else:
    RES = RAIZ / "resultados"
    CFG_MOD = RAIZ / "configs" / "modelos"
    CFG_EXP = RAIZ / "configs" / "experimento.yaml"
