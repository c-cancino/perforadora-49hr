"""E5 (parte 2) y E6. Para cada conjunto r: ajusta cada modelo con la configuración
elegida en E5 y la semilla de entrenamiento del conjunto, y genera los pronósticos a
un paso de validación y prueba en el escenario base y en los dos escenarios de
sensibilidad (con el mismo modelo ajustado, sin reentrenar).

Uso: python e6_ejecutar.py [modelo ...]   (retoma lo que falte; no sobrescribe)
Paralelo: PARTE=k/n procesa solo los conjuntos r con (r - 1) % n == k.
"""
import json
import os
import sys
import time

import numpy as np
import yaml

from comun import CFG_EXP, CFG_MOD, DATOS, RAIZ, RES
from perforadora.datos import preparar
from perforadora.modelos import MODELOS, pronosticar
from perforadora.registro import registrar
from perforadora.simulador import cargar_config, cargar_conjunto

exp = yaml.safe_load(open(CFG_EXP))
sim = cargar_config(RAIZ / "configs" / "simulador.yaml")
R = sim["experimento"]["R"]
ESCENARIOS = list(sim["escenarios"])

for nombre in sys.argv[1:] or ["arima", "reglas", "deepar", "tft", "chronos2"]:
    cfg = json.loads((RES / "e5_busqueda" / f"{nombre}.json").read_text())["elegida"]["config"]
    k_parte, n_partes = map(int, os.environ.get("PARTE", "0/1").split("/"))
    for r in range(1, R + 1):
        if (r - 1) % n_partes != k_parte:
            continue
        destino = {e: RES / "pronosticos" / e / nombre / f"conjunto_{r:02d}.npz" for e in ESCENARIOS}
        if all(d.exists() for d in destino.values()):
            continue
        semilla = exp["semilla_entrenamiento_base"] + r
        datos, _ = cargar_conjunto(DATOS / "base", r)
        prep = preparar(datos)
        t0 = time.time()
        m = MODELOS[nombre](cfg, semilla=semilla).ajustar(prep)
        t_aj = time.time() - t0
        tiempos = {}
        for esc in ESCENARIOS:
            d_e = datos if esc == "base" else cargar_conjunto(DATOS / esc, r)[0]
            p_e = prep if esc == "base" else preparar(d_e, (prep.media, prep.desv))
            t1 = time.time()
            q = pronosticar(m, p_e, p_e.i_val, p_e.T)
            tiempos[esc] = time.time() - t1
            destino[esc].parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destino[esc], cuantiles=p_e.a_original(q).astype(np.float32),
                                t_ini=p_e.i_val, semilla=semilla)
        info = {"conjunto": r, "semilla": semilla, "seg_ajuste": round(t_aj, 1),
                "seg_pronostico": {k: round(v, 1) for k, v in tiempos.items()},
                "detalle": m.descripcion()}
        registrar(f"e6_{nombre}_r{r:02d}", cfg, info)
        print(f"{nombre} r={r}: ajuste {t_aj:.0f}s, pronóstico {sum(tiempos.values()):.0f}s", flush=True)
