"""Simulador del arranque de la perforadora eléctrica rotativa 49HR (etapa E2).

Cada fila del conjunto generado es un arranque. El simulador produce las diez
variables del sistema (Tabla de variables del informe), las horas de operación,
el último análisis de laboratorio asignado a cada arranque y la verdad de
referencia de las fallas (que nunca se entrega a los modelos).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

VARIABLES = [
    "corriente_arranque", "voltaje_barras", "temp_devanados", "temp_sala",
    "temp_aceite", "presion_aceite", "hierro_aceite", "viscosidad_40",
    "vel_rms_motor", "acel_rms_caja",
]
# Variables sobre las que se pronostica y se evalúa la alerta (m = 6, sección 4.2.1).
MONITOREADAS = [
    "corriente_arranque", "temp_devanados", "temp_aceite",
    "presion_aceite", "vel_rms_motor", "acel_rms_caja",
]
# Covariables: condicionan a las monitoreadas o cambian solo cada 125 h.
COVARIABLES = ["voltaje_barras", "temp_sala", "hierro_aceite", "viscosidad_40"]
TRAMOS = ["entrenamiento", "validacion", "prueba"]


def cargar_config(ruta: str | Path) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    """Proceso AR(1) estacionario de media cero."""
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd / np.sqrt(1 - phi**2))
    eps = rng.normal(0.0, sd, n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def _sd_marginal(phi: float, sd: float) -> float:
    return sd / np.sqrt(1 - phi**2)


@dataclass
class Conjunto:
    datos: pd.DataFrame      # una fila por arranque
    episodios: pd.DataFrame  # una fila por falla simulada
    semilla: int
    escenario: str


def tipos_de_prueba(cfg: dict) -> list[list[str]]:
    """Reparte los tipos de las fallas de prueba para que, al sumar los R
    conjuntos, los cuatro tipos tengan el mismo número de fallas."""
    R = cfg["experimento"]["R"]
    n = cfg["fallas"]["por_tramo"]["prueba"]
    tipos = cfg["fallas"]["tipos"]
    total = R * n
    if total % len(tipos):
        raise ValueError("R * fallas de prueba debe ser múltiplo del número de tipos")
    rng = np.random.default_rng(cfg["experimento"]["semilla_tipos"])
    lista = np.array(tipos * (total // len(tipos)))
    rng.shuffle(lista)
    return [list(lista[r * n:(r + 1) * n]) for r in range(R)]


def _ubicar_fallas(rng, inicio: int, fin: int, n: int, sep: int, margen: int) -> list[int]:
    """Posiciones de n fallas en [inicio + margen, fin - 1] con separación mínima."""
    if n == 0:
        return []
    for _ in range(100_000):
        pos = np.sort(rng.integers(inicio + margen, fin, size=n))
        if n == 1 or np.all(np.diff(pos) >= sep):
            return [int(p) for p in pos]
    raise RuntimeError("No se pudieron ubicar las fallas con la separación pedida")


def simular(cfg: dict, r: int, escenario: str = "base") -> Conjunto:
    """Genera el conjunto r (1..R) en el escenario indicado.

    El escenario cambia solo la magnitud de las derivas o el nivel de ruido;
    las posiciones, tipos y duraciones de las fallas, los arranques por día y
    las horas de operación son idénticos entre escenarios del mismo r, porque
    se sortean con generadores independientes de la misma semilla.
    """
    semilla = cfg["experimento"]["semilla_base"] + r
    esc = cfg["escenarios"][escenario]
    k_mag, k_ruido = esc["magnitud"], esc["ruido"]
    ss = np.random.SeedSequence(semilla)
    rng_op, rng_fallas, rng_ruido = (np.random.default_rng(s) for s in ss.spawn(3))

    # --- Operación: arranques, días, meses, horas -------------------------
    op = cfg["operacion"]
    lo, hi = op["arranques_por_dia"]
    por_dia = rng_op.integers(lo, hi + 1, size=op["dias"])
    dia = np.repeat(np.arange(op["dias"]), por_dia)
    n = len(dia)
    mes = np.minimum((dia / (op["dias"] / 12)).astype(int) + 1, 12)
    horas = rng_op.uniform(*op["horas_por_arranque"], size=n)
    horas_acum_inicio = np.concatenate([[0.0], np.cumsum(horas)[:-1]])
    # Índice del último análisis disponible al momento del arranque.
    lab_idx = np.floor(horas_acum_inicio / op["horas_entre_laboratorios"]).astype(int)

    tramo = np.empty(n, dtype=object)
    for nombre in TRAMOS:
        m0, m1 = cfg["particion"][nombre]
        tramo[(mes >= m0) & (mes <= m1)] = nombre

    # --- Fallas: posiciones, tipos y derivas --------------------------------
    fcfg = cfg["fallas"]
    tipos_prueba = tipos_de_prueba(cfg)[r - 1]
    episodios = []
    for nombre in TRAMOS:
        idx = np.flatnonzero(tramo == nombre)
        k = fcfg["por_tramo"][nombre]
        pos = _ubicar_fallas(rng_fallas, idx[0], idx[-1] + 1, k,
                             fcfg["separacion_minima"], fcfg["margen_inicio_tramo"])
        if nombre == "prueba":
            tipos = tipos_prueba
        else:
            tipos = list(rng_fallas.choice(fcfg["tipos"], size=k))
        for tf, tipo in zip(pos, tipos):
            D = int(rng_fallas.integers(fcfg["deriva_arranques"][0], fcfg["deriva_arranques"][1] + 1))
            episodios.append({"t_falla": tf, "tipo": str(tipo), "D": D,
                              "inicio_deriva": tf - D, "tramo": nombre})
    ep = pd.DataFrame(episodios).sort_values("t_falla").reset_index(drop=True)

    # Progreso de la deriva p_t en [0, 1] por tipo; 1 en el arranque de la falla.
    progreso = {t: np.zeros(n) for t in fcfg["tipos"]}
    for e in ep.itertuples():
        k = np.arange(1, e.D + 1)
        progreso[e.tipo][e.inicio_deriva:e.t_falla] = (k / e.D) ** fcfg["forma_deriva"]
        progreso[e.tipo][e.t_falla] = 1.0

    # --- Comportamiento normal ----------------------------------------------
    v = cfg["variables"]
    def ruido_ar(nombre, clave="ar"):
        phi, sd = v[nombre][clave]
        return _ar1(rng_ruido, n, phi, sd * k_ruido), _sd_marginal(phi, sd)

    x = {}
    e, _ = ruido_ar("voltaje_barras")
    x["voltaje_barras"] = v["voltaje_barras"]["nominal"] + e
    e, _ = ruido_ar("temp_sala")
    estacional = v["temp_sala"]["amplitud_estacional"] * np.cos(2 * np.pi * dia / op["dias"])
    x["temp_sala"] = v["temp_sala"]["nominal"] + estacional + e
    e, sd_i = ruido_ar("corriente_arranque")
    x["corriente_arranque"] = (v["corriente_arranque"]["nominal"]
                               * x["voltaje_barras"] / v["voltaje_barras"]["nominal"] + e)
    e, sd_td = ruido_ar("temp_devanados")
    x["temp_devanados"] = v["temp_devanados"]["base"] + v["temp_devanados"]["coef_sala"] * x["temp_sala"] + e
    e, sd_ta = ruido_ar("temp_aceite")
    x["temp_aceite"] = v["temp_aceite"]["base"] + v["temp_aceite"]["coef_sala"] * x["temp_sala"] + e
    e, sd_p = ruido_ar("presion_aceite")
    ta_media = v["temp_aceite"]["base"] + v["temp_aceite"]["coef_sala"] * v["temp_sala"]["nominal"]
    e_vm, sd_vm = ruido_ar("vel_rms_motor", "ar_log")
    e_ac, sd_ac = ruido_ar("acel_rms_caja", "ar_log")

    # --- Firmas de falla (deterioro) ----------------------------------------
    f = cfg["firmas"]
    p1, p2, p3, p4 = (progreso[t] for t in ["F1", "F2", "F3", "F4"])
    x["corriente_arranque"] += k_mag * f["F1"]["corriente_arranque"] * sd_i * p1
    x["temp_devanados"] += k_mag * f["F1"]["temp_devanados"] * sd_td * p1
    x["temp_aceite"] += k_mag * f["F4"]["temp_aceite"] * sd_ta * p4
    # La presión depende de la temperatura del aceite (incluida su deriva).
    x["presion_aceite"] = (v["presion_aceite"]["nominal"]
                           + v["presion_aceite"]["coef_temp_aceite"] * (x["temp_aceite"] - ta_media)
                           + e + k_mag * f["F4"]["presion_aceite"] * sd_p * p4)
    x["vel_rms_motor"] = v["vel_rms_motor"]["nominal"] * np.exp(
        e_vm + k_mag * f["F2"]["vel_rms_motor"] * sd_vm * p2)
    x["acel_rms_caja"] = v["acel_rms_caja"]["nominal"] * np.exp(
        e_ac + k_mag * f["F3"]["acel_rms_caja"] * sd_ac * p3)

    # --- Laboratorio: un análisis cada 125 h; cada arranque recibe el último --
    n_lab = lab_idx.max() + 1
    lab_fe = v["hierro_aceite"]["nominal"] + rng_ruido.normal(0, v["hierro_aceite"]["sd"] * k_ruido, n_lab)
    lab_visc = v["viscosidad_40"]["nominal"] * (1 + rng_ruido.normal(0, v["viscosidad_40"]["sd_relativa"] * k_ruido, n_lab))
    # Arranque en que se toma cada muestra: el primero cuyo inicio supera k * 125 h.
    t_muestra = np.searchsorted(horas_acum_inicio, np.arange(n_lab) * op["horas_entre_laboratorios"])
    t_muestra = np.minimum(t_muestra, n - 1)
    ret = fcfg["retardo_hierro"]
    p3_ret = np.concatenate([np.zeros(ret), p3[:-ret]]) if ret else p3
    lab_fe = lab_fe + k_mag * f["F3"]["hierro_aceite_ppm"] * p3_ret[t_muestra]
    lab_visc = lab_visc * (1 + k_mag * f["F4"]["viscosidad_relativa"] * p4[t_muestra])
    x["hierro_aceite"] = lab_fe[lab_idx]
    x["viscosidad_40"] = lab_visc[lab_idx]

    # --- Verdad de referencia ---------------------------------------------
    falla = np.zeros(n, dtype=int)
    tipo_falla = np.array([""] * n, dtype=object)
    en_deriva = np.zeros(n, dtype=int)
    for e_ in ep.itertuples():
        falla[e_.t_falla] = 1
        tipo_falla[e_.inicio_deriva:e_.t_falla + 1] = e_.tipo
        en_deriva[e_.inicio_deriva:e_.t_falla] = 1

    datos = pd.DataFrame({
        "t": np.arange(n), "dia": dia + 1, "mes": mes, "tramo": tramo,
        "horas_operacion": horas, "horas_acumuladas": horas_acum_inicio + horas,
        "indice_laboratorio": lab_idx,
        **{k: x[k] for k in VARIABLES},
        "falla": falla, "en_deriva": en_deriva, "tipo_falla": tipo_falla,
    })
    return Conjunto(datos=datos, episodios=ep, semilla=semilla, escenario=escenario)


def guardar(c: Conjunto, carpeta: Path, r: int) -> dict:
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"conjunto_{r:02d}.csv"
    c.datos.to_csv(ruta, index=False, float_format="%.6f")
    c.episodios.to_csv(carpeta / f"episodios_{r:02d}.csv", index=False)
    return {"archivo": ruta.name, "sha256": sha256(ruta), "arranques": len(c.datos),
            "semilla": c.semilla}


def sha256(ruta: Path) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def cargar_conjunto(carpeta: Path, r: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    datos = pd.read_csv(carpeta / f"conjunto_{r:02d}.csv", keep_default_na=False)
    ep = pd.read_csv(carpeta / f"episodios_{r:02d}.csv")
    return datos, ep
