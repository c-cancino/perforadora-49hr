"""Análisis exploratorios (NO confirmatorios), definidos después de ver los resultados
principales. No reemplazan el contraste de la hipótesis; se informan aparte.

X1. Chronos-2 sin ajuste fino (zero-shot) con contexto de 30, 60, 120 y 512 arranques.
X2. Modelos reentrenados con los datos del escenario de ruido doble (en el
    protocolo principal se reutilizan los modelos del escenario base).
X3. Reglas de alerta alternativas sobre los pronósticos ya guardados:
    intervalo del 90 % (cuantiles 0,05 y 0,95) con persistencia 2 y 3, e
    intervalo del 98 % sin persistencia y con persistencia 3.

Uso: python x_exploratorios.py [x1] [x2] [x3] [resumen]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

from comun import DATOS, RAIZ, RES
from perforadora.datos import CUANTILES, preparar
from perforadora.estadistica import bootstrap_conjuntos, mcnemar_exacta
from perforadora.evaluacion import calidad, contar
from perforadora.modelos import MODELOS, pronosticar
from perforadora.registro import registrar
from perforadora.simulador import MONITOREADAS, cargar_conjunto

exp = yaml.safe_load(open(RAIZ / "configs" / "experimento.yaml"))
R = 10
H0 = exp["horizonte_principal"]
X = RES / "exploratorio"
PRON = X / "pronosticos"
pasos = sys.argv[1:] or ["x1", "x2", "x3", "resumen"]


def elegida(nombre):
    return json.loads((RES / "e5_busqueda" / f"{nombre}.json").read_text())["elegida"]["config"]


def guardar(ruta, prep, q, semilla):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, cuantiles=prep.a_original(q).astype(np.float32), t_ini=prep.i_val, semilla=semilla)


def alertas_regla(y, q, i_inf, i_sup, persistencia):
    e = ((y < q[:, :, i_inf]) | (y > q[:, :, i_sup])).astype(int)
    A = e.copy()
    for k in range(1, persistencia):
        prev = np.vstack([np.zeros((k, e.shape[1]), int), e[:-k]])
        A = A * prev
    return A.max(axis=1)


def evaluar(esc_datos, carpeta, etiqueta, i_inf=0, i_sup=20, persistencia=2):
    """Métricas en prueba y tabla por falla (H = 10) para los pronósticos de una carpeta."""
    mets, fallas, cal = [], [], []
    for r in range(1, R + 1):
        f = carpeta / f"conjunto_{r:02d}.npz"
        if not f.exists():
            continue
        datos, ep = cargar_conjunto(DATOS / esc_datos, r)
        y = datos[MONITOREADAS].to_numpy()
        z = np.load(f)
        q, t0 = z["cuantiles"].astype(float), int(z["t_ini"])
        prueba = (datos.tramo == "prueba").to_numpy()
        i_p = int(np.flatnonzero(prueba)[0])
        A = alertas_regla(y[t0:], q, i_inf, i_sup, persistencia)[i_p - t0:]
        horas = (datos.horas_acumuladas - datos.horas_operacion).to_numpy()
        m, pf = contar(A, i_p, ep[ep.tramo == "prueba"], H0, horas, datos.loc[prueba, "mes"].nunique())
        mets.append({"conjunto": r, **m})
        fallas.append(pf.assign(conjunto=r))
        sano = ((datos.en_deriva == 0) & (datos.falla == 0)).to_numpy()[i_p:]
        cal.append(calidad(y[i_p:], q[i_p - t0:], sano).mean())
    if not mets:
        return {"conjuntos": 0}, None
    met = pd.DataFrame(mets)
    c = pd.DataFrame(cal).mean()
    return {"analisis": etiqueta, "conjuntos": len(met), "tfn": met.tasa_falsos_negativos.mean(),
            "falsas_alarmas_mes": met.falsas_alarmas_por_mes.mean(), "precision": met.precision.mean(),
            "f1": met.f1.mean(), "anticipacion": met.anticipacion_media_arranques.mean(),
            "cobertura_98": c.cobertura_98}, pd.concat(fallas)


# ----------------------------------------------------------------- X1 -----
if "x1" in pasos:
    for C in [30, 60, 120, 512]:
        cfg = {"contexto": C, "pasos": 0}
        m = None
        for r in range(1, R + 1):
            ruta = PRON / "base" / f"chronos2_zeroshot_c{C}" / f"conjunto_{r:02d}.npz"
            if ruta.exists():
                continue
            datos, _ = cargar_conjunto(DATOS / "base", r)
            prep = preparar(datos)
            m = m or MODELOS["chronos2"](cfg, semilla=0).ajustar(prep)  # sin ajuste: mismo modelo
            guardar(ruta, prep, pronosticar(m, prep, prep.i_val, prep.T), 0)
        print("X1 contexto", C, "listo", flush=True)

# ----------------------------------------------------------------- X2 -----
if "x2" in pasos:
    # Paralelo: X2_MODELOS=tft,chronos2 y PARTE=k/n (conjuntos r con (r - 1) % n == k).
    k_parte, n_partes = map(int, os.environ.get("PARTE", "0/1").split("/"))
    for nombre in os.environ.get("X2_MODELOS", "arima,deepar,tft,chronos2,reglas").split(","):
        cfg = elegida(nombre)
        for r in range(1, R + 1):
            if (r - 1) % n_partes != k_parte:
                continue
            ruta = PRON / "ruido_doble" / f"{nombre}_reentrenado" / f"conjunto_{r:02d}.npz"
            if ruta.exists():
                continue
            semilla = exp["semilla_entrenamiento_base"] + r
            datos, _ = cargar_conjunto(DATOS / "ruido_doble", r)
            prep = preparar(datos)  # normalización propia del escenario
            t = time.time()
            m = MODELOS[nombre](cfg, semilla=semilla).ajustar(prep)
            guardar(ruta, prep, pronosticar(m, prep, prep.i_val, prep.T), semilla)
            print(f"X2 {nombre} r={r} {time.time() - t:.0f}s", flush=True)

# ------------------------------------------------------- resumen (X1-X3) --
if "resumen" in pasos or "x3" in pasos:
    filas = []
    base_pf = {}
    for mod in ["arima", "deepar", "tft", "chronos2", "reglas"]:
        res, pf = evaluar("base", RES / "pronosticos" / "base" / mod, f"principal: {mod}")
        filas.append({"grupo": "principal (base)", "modelo": mod, **res})
        base_pf[mod] = pf
    if "resumen" in pasos:
        for C in [30, 60, 120, 512]:
            res, pf = evaluar("base", PRON / "base" / f"chronos2_zeroshot_c{C}", f"X1 c={C}")
            if res["conjuntos"]:
                filas.append({"grupo": "X1 Chronos-2 zero-shot", "modelo": f"chronos2_zs_c{C}", **res})
                base_pf[f"chronos2_zs_c{C}"] = pf
        for mod in ["arima", "deepar", "tft", "chronos2", "reglas"]:
            res, _ = evaluar("ruido_doble", RES / "pronosticos" / "ruido_doble" / mod, "")
            filas.append({"grupo": "X2 ruido doble, sin reentrenar", "modelo": mod, **res})
            res, _ = evaluar("ruido_doble", PRON / "ruido_doble" / f"{mod}_reentrenado", "")
            if res["conjuntos"]:
                filas.append({"grupo": "X2 ruido doble, reentrenado", "modelo": mod, **res})
    reglas_alerta = {"90 %, persistencia 2": (1, 19, 2), "90 %, persistencia 3": (1, 19, 3),
                     "98 %, sin persistencia": (0, 20, 1), "98 %, persistencia 3": (0, 20, 3)}
    for nombre_r, (a, b, k) in reglas_alerta.items():
        for mod in ["arima", "deepar", "tft", "chronos2", "reglas"]:
            res, _ = evaluar("base", RES / "pronosticos" / "base" / mod, "", a, b, k)
            filas.append({"grupo": f"X3 alerta {nombre_r}", "modelo": mod, **res})
    tabla = pd.DataFrame(filas).drop(columns="analisis")
    X.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(X / "resumen_exploratorio.csv", index=False)

    # Comparación pareada descriptiva de las variantes zero-shot frente a ARIMA (sin corrección: exploratorio).
    comp = []
    for k, pf in base_pf.items():
        if k.startswith("chronos2_zs"):
            par = pf.merge(base_pf["arima"], on=["conjunto", "t_falla"], suffixes=("", "_arima"))
            t = mcnemar_exacta(par.detectada.to_numpy(), par.detectada_arima.to_numpy())
            b = bootstrap_conjuntos(par, "detectada", "detectada_arima", exp["bootstrap"])
            comp.append({"modelo": k, **t, **b})
    pd.DataFrame(comp).to_csv(X / "x1_vs_arima.csv", index=False)
    registrar("exploratorios", {"pasos": pasos}, {"resumen": "resultados/exploratorio/resumen_exploratorio.csv"})
    pd.set_option("display.width", 220)
    print(tabla.round(3).to_string())
    print(pd.DataFrame(comp).round(4).to_string())

    # Figura X3: compromiso TFN vs falsas alarmas para cada modelo con las 5 reglas de alerta.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nombres = {"arima": "ARIMA", "deepar": "DeepAR", "tft": "TFT", "chronos2": "Chronos-2", "reglas": "Reglas"}
    sel = tabla[tabla.grupo.str.startswith("principal") | tabla.grupo.str.startswith("X3")].copy()
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for mod, g in sel.groupby("modelo"):
        g = g.sort_values("falsas_alarmas_mes")
        ax.plot(g.falsas_alarmas_mes, g.tfn, "o-", label=nombres[mod])
        p = g[g.grupo.str.startswith("principal")]
        ax.scatter(p.falsas_alarmas_mes, p.tfn, s=140, facecolors="none", edgecolors="k")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Falsas alarmas por mes (escala logarítmica)")
    ax.set_ylabel("Tasa de falsos negativos (H = 10)")
    ax.set_title("Exploratorio X3: compromiso según la regla de alerta\n(círculo negro = regla principal: 98 %, persistencia 2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(X / "x3_compromiso_reglas_alerta.png", dpi=130)
