"""Bitácora de corridas: cada corrida guarda su configuración, el commit y sus resultados
en un archivo propio; nunca se sobrescribe una corrida anterior (sección 4.3.1)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def commit_actual() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RAIZ, text=True).strip()
        sucio = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "configs", "scripts"],
                                        cwd=RAIZ, text=True).strip()
        return h + ("+cambios_sin_commit" if sucio else "")
    except Exception:
        return "sin_git"


def entorno() -> dict:
    info = {"python": sys.version.split()[0], "plataforma": platform.platform()}
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass
    return info


def registrar(etapa: str, configuracion: dict, resultados: dict) -> Path:
    carpeta = RAIZ / "resultados" / "corridas"
    carpeta.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime("%Y%m%d-%H%M%S")
    corrida = os.environ.get("CORRIDA")
    if corrida:
        etapa = f"{corrida}_{etapa}"
    ruta = carpeta / f"{marca}_{etapa}.json"
    n = 1
    while ruta.exists():
        ruta = carpeta / f"{marca}_{etapa}_{n}.json"
        n += 1
    ruta.write_text(json.dumps({"etapa": etapa, "fecha": marca, "commit": commit_actual(),
                                "entorno": entorno(), "configuracion": configuracion,
                                "resultados": resultados}, indent=2, ensure_ascii=False,
                               default=str), encoding="utf-8")
    return ruta
