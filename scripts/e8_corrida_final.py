"""Arma la corrida final según configs/corrida_final/regla.yaml: para cada modelo toma
los pronósticos de la corrida (1 o 2) cuya configuración elegida tuvo menor CRPS en
validación. No mira el tramo de prueba. Después se analiza con:
    CORRIDA=final python e7_analizar.py
"""
import json
import shutil

import yaml

from comun import RAIZ

regla = yaml.safe_load(open(RAIZ / "configs" / "corrida_final" / "regla.yaml"))
carpetas = {"corrida_1": RAIZ / "resultados", "corrida_2": RAIZ / "resultados" / "corrida_v2"}
destino = RAIZ / "resultados" / "corrida_final"
eleccion = {}
for m in regla["modelos"]:
    cand = {}
    for nombre, c in carpetas.items():
        f = c / "e5_busqueda" / f"{m}.json"
        if f.exists():
            e = json.loads(f.read_text())["elegida"]
            cand[nombre] = {"crps_validacion": e["crps_validacion"], "config": e["config"]}
    gan = min(cand, key=lambda k: cand[k]["crps_validacion"])
    eleccion[m] = {"corrida": gan, **cand[gan], "candidatas": cand}
    for esc_dir in (carpetas[gan] / "pronosticos").iterdir():
        d = destino / "pronosticos" / esc_dir.name / m
        d.mkdir(parents=True, exist_ok=True)
        for npz in (esc_dir / m).glob("*.npz"):
            shutil.copy2(npz, d / npz.name)
    print(f"{m}: {gan} (CRPS validación {cand[gan]['crps_validacion']:.4f})")
(destino / "eleccion.json").write_text(json.dumps(eleccion, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
(destino / "e5_busqueda").mkdir(exist_ok=True)
for m, e in eleccion.items():
    (destino / "e5_busqueda" / f"{m}.json").write_text(json.dumps({"elegida": {"config": e["config"],
        "crps_validacion": e["crps_validacion"], "corrida": e["corrida"]}, "todas": []}, indent=2,
        ensure_ascii=False, default=str), encoding="utf-8")
