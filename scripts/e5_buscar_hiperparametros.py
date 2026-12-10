"""E5 (parte 1). Búsqueda aleatoria de hiperparámetros con el mismo presupuesto
(número de configuraciones) para DeepAR, TFT y Chronos-2, solo en el primer
conjunto y con el CRPS de los arranques sanos de validación. Las reglas eligen W
con el mismo criterio. El tramo de prueba no se toca.

Uso: python e5_buscar_hiperparametros.py [modelo ...]
"""
import itertools
import json
import sys
import time

import numpy as np
import yaml

from comun import DATOS, RAIZ, RES
from perforadora.datos import preparar
from perforadora.evaluacion import crps_cuantiles
from perforadora.modelos import MODELOS, pronosticar
from perforadora.registro import registrar
from perforadora.simulador import cargar_conjunto

exp = yaml.safe_load(open(RAIZ / "configs" / "experimento.yaml"))
r = exp["conjunto_busqueda"]
datos, _ = cargar_conjunto(DATOS / "base", r)
prep = preparar(datos)
sano_val = ((datos.en_deriva == 0) & (datos.falla == 0)).to_numpy()[prep.i_val:prep.i_prueba]
y_val = prep.X[prep.i_val:prep.i_prueba][:, prep.idx_mon]
semilla_ent = exp["semilla_entrenamiento_base"] + r
SALIDA = RES / "e5_busqueda"
SALIDA.mkdir(parents=True, exist_ok=True)


def configuraciones(nombre):
    c = yaml.safe_load(open(RAIZ / "configs" / "modelos" / f"{nombre}.yaml"))
    esp = c.get("espacio") or {}
    if not esp:
        return [dict(c["fijos"])]
    if c.get("busqueda") == "grilla":
        claves = list(esp)
        return [{**c["fijos"], **dict(zip(claves, v))} for v in itertools.product(*esp.values())]
    rng = np.random.default_rng(exp["semilla_busqueda"] + sum(map(ord, nombre)))
    todas = [dict(zip(esp, v)) for v in itertools.product(*esp.values())]
    elegidas = rng.choice(len(todas), size=exp["configuraciones_por_modelo"], replace=False)
    return [{**c["fijos"], **todas[i]} for i in elegidas]


for nombre in sys.argv[1:] or ["arima", "reglas", "deepar", "tft", "chronos2"]:
    filas = []
    for i, cfg in enumerate(configuraciones(nombre)):
        t0 = time.time()
        m = MODELOS[nombre](cfg, semilla=semilla_ent).ajustar(prep)
        t_aj = time.time() - t0
        q = pronosticar(m, prep, prep.i_val, prep.i_prueba)
        crps = float(crps_cuantiles(y_val[sano_val], q[sano_val]).mean())
        filas.append({"config": cfg, "crps_validacion": crps, "seg_ajuste": round(t_aj, 1),
                      "seg_total": round(time.time() - t0, 1), "detalle": m.descripcion()})
        print(f"{nombre} {i + 1}: CRPS={crps:.4f}  ajuste={t_aj:.0f}s  {cfg}", flush=True)
    mejor = min(filas, key=lambda f: f["crps_validacion"])
    (SALIDA / f"{nombre}.json").write_text(json.dumps({"elegida": mejor, "todas": filas}, indent=2,
                                                      ensure_ascii=False, default=str), encoding="utf-8")
    registrar(f"e5_busqueda_{nombre}", {"conjunto": r, "semilla_entrenamiento": semilla_ent},
              {"elegida": mejor["config"], "crps": mejor["crps_validacion"], "n": len(filas)})
    print(f"==> {nombre}: elegida {mejor['config']} (CRPS {mejor['crps_validacion']:.4f})", flush=True)
