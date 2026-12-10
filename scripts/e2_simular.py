"""E2. Genera los R conjuntos de datos en los tres escenarios y comprueba que
la misma semilla produce archivos idénticos (hash SHA-256)."""
import json
import tempfile
from pathlib import Path

from comun import CFG_SIM, DATOS
from perforadora.registro import registrar
from perforadora.simulador import cargar_config, guardar, simular

cfg = cargar_config(CFG_SIM)
R = cfg["experimento"]["R"]
manifiesto = {}
for esc in cfg["escenarios"]:
    manifiesto[esc] = []
    for r in range(1, R + 1):
        c = simular(cfg, r, esc)
        info = guardar(c, DATOS / esc, r)
        # Reproducibilidad: regenerar con la misma semilla y comparar el hash.
        with tempfile.TemporaryDirectory() as tmp:
            info2 = guardar(simular(cfg, r, esc), Path(tmp), r)
        assert info["sha256"] == info2["sha256"], f"{esc} r={r} no es reproducible"
        info["fallas"] = c.episodios.to_dict("records")
        manifiesto[esc].append(info)
        print(f"{esc:13s} r={r:2d}  arranques={info['arranques']}  sha256={info['sha256'][:12]}  ok")
(DATOS / "manifiesto.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
registrar("e2_simular", cfg, {"manifiesto": "datos/manifiesto.json",
                               "hashes": {e: [i["sha256"] for i in v] for e, v in manifiesto.items()}})
