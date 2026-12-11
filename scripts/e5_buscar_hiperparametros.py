"""E5 (parte 1). Búsqueda aleatoria de hiperparámetros con el mismo presupuesto
(número de configuraciones) para DeepAR, TFT y Chronos-2, solo en el primer
conjunto y con el CRPS de los arranques sanos de validación. Las reglas eligen W
con el mismo criterio. El tramo de prueba no se toca.

Uso: python e5_buscar_hiperparametros.py [modelo ...]
Paralelo: PARTE=k/n evalúa solo las configuraciones i con i % n == k. Cada
configuración se guarda en parciales/ y no se repite; la elección se hace
cuando están todas (las partes se reparten el trabajo, no cambian el resultado).
"""
import itertools
import json
import sys
import time

import numpy as np
import yaml

from comun import CFG_EXP, CFG_MOD, DATOS, RAIZ, RES
from perforadora.datos import preparar
from perforadora.evaluacion import crps_cuantiles
from perforadora.modelos import MODELOS, pronosticar
from perforadora.registro import registrar
from perforadora.simulador import cargar_conjunto

exp = yaml.safe_load(open(CFG_EXP))
r = exp["conjunto_busqueda"]
datos, _ = cargar_conjunto(DATOS / "base", r)
prep = preparar(datos)
sano_val = ((datos.en_deriva == 0) & (datos.falla == 0)).to_numpy()[prep.i_val:prep.i_prueba]
y_val = prep.X[prep.i_val:prep.i_prueba][:, prep.idx_mon]
semilla_ent = exp["semilla_entrenamiento_base"] + r
SALIDA = RES / "e5_busqueda"
SALIDA.mkdir(parents=True, exist_ok=True)


def configuraciones(nombre):
    c = yaml.safe_load(open(CFG_MOD / f"{nombre}.yaml"))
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
    import os
    k, n_partes = map(int, os.environ.get("PARTE", "0/1").split("/"))
    parciales = SALIDA / "parciales"
    parciales.mkdir(exist_ok=True)
    todas_cfg = configuraciones(nombre)
    for i, cfg in enumerate(todas_cfg):
        f_parcial = parciales / f"{nombre}_{i:02d}.json"
        if i % n_partes != k or f_parcial.exists():
            continue
        t0 = time.time()
        m = MODELOS[nombre](cfg, semilla=semilla_ent).ajustar(prep)
        t_aj = time.time() - t0
        q = pronosticar(m, prep, prep.i_val, prep.i_prueba)
        crps = float(crps_cuantiles(y_val[sano_val], q[sano_val]).mean())
        f_parcial.write_text(json.dumps({"i": i, "config": cfg, "crps_validacion": crps, "seg_ajuste": round(t_aj, 1),
                                         "seg_total": round(time.time() - t0, 1), "detalle": m.descripcion()},
                                        ensure_ascii=False, default=str), encoding="utf-8")
        print(f"{nombre} {i + 1}: CRPS={crps:.4f}  ajuste={t_aj:.0f}s  {cfg}", flush=True)
    filas = [json.loads((parciales / f"{nombre}_{i:02d}.json").read_text()) for i in range(len(todas_cfg))
             if (parciales / f"{nombre}_{i:02d}.json").exists()]
    if len(filas) < len(todas_cfg):
        print(f"{nombre}: {len(filas)}/{len(todas_cfg)} configuraciones listas; falta(n) otra(s) parte(s)", flush=True)
        continue
    mejor = min(filas, key=lambda f: f["crps_validacion"])
    (SALIDA / f"{nombre}.json").write_text(json.dumps({"elegida": mejor, "todas": filas}, indent=2,
                                                      ensure_ascii=False, default=str), encoding="utf-8")
    registrar(f"e5_busqueda_{nombre}", {"conjunto": r, "semilla_entrenamiento": semilla_ent},
              {"elegida": mejor["config"], "crps": mejor["crps_validacion"], "n": len(filas)})
    print(f"==> {nombre}: elegida {mejor['config']} (CRPS {mejor['crps_validacion']:.4f})", flush=True)
