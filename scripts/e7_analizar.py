"""E6 (evaluación) y análisis (sección 4.3.2).

Aplica la regla de alerta y las reglas de conteo a los pronósticos guardados,
calcula todas las métricas en el tramo de prueba, contrasta la hipótesis y
produce tablas y gráficos en resultados/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from comun import DATOS, RAIZ, RES
from perforadora.estadistica import bootstrap_conjuntos, bootstrap_media, holm, mcnemar_exacta
from perforadora.evaluacion import alertas, calidad, contar, excedencias
from perforadora.modelos import PRINCIPALES
from perforadora.registro import registrar
from perforadora.simulador import MONITOREADAS, cargar_config, cargar_conjunto

exp = yaml.safe_load(open(RAIZ / "configs" / "experimento.yaml"))
sim = cargar_config(RAIZ / "configs" / "simulador.yaml")
R = sim["experimento"]["R"]
ESCENARIOS = list(sim["escenarios"])
MODELOS = ["arima", "deepar", "tft", "chronos2", "reglas"]
NOMBRE = {"arima": "ARIMA", "deepar": "DeepAR", "tft": "TFT", "chronos2": "Chronos-2", "reglas": "Reglas"}
H0 = exp["horizonte_principal"]
TAB = RES / "tablas"
FIG = RES / "figuras"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

metricas, fallas, calid, alertas_arr = [], [], [], []
for esc in ESCENARIOS:
    for r in range(1, R + 1):
        datos, ep = cargar_conjunto(DATOS / esc, r)
        y = datos[MONITOREADAS].to_numpy()
        horas_inicio = (datos.horas_acumuladas - datos.horas_operacion).to_numpy()
        prueba = (datos.tramo == "prueba").to_numpy()
        i_p = int(np.flatnonzero(prueba)[0])
        n_meses = datos.loc[prueba, "mes"].nunique()
        sano = ((datos.en_deriva == 0) & (datos.falla == 0)).to_numpy()
        ep_p = ep[ep.tramo == "prueba"]
        for mod in MODELOS:
            f = RES / "pronosticos" / esc / mod / f"conjunto_{r:02d}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            q, t0 = z["cuantiles"].astype(float), int(z["t_ini"])
            # Alertas sobre validación + prueba, para que la persistencia del primer
            # arranque de prueba considere el arranque anterior.
            e = excedencias(y[t0:], q)
            A = alertas(e)
            A_p = A[i_p - t0:]
            if esc == "base":
                alertas_arr.append(pd.DataFrame({"conjunto": r, "modelo": mod, "t": np.arange(i_p, len(datos)),
                                                 "alerta": A_p}))
            for H in exp["horizontes"]:
                m, pf = contar(A_p, i_p, ep_p, H, horas_inicio, n_meses)
                metricas.append({"escenario": esc, "conjunto": r, "modelo": mod, "H": H, **m})
                fallas.append(pf.assign(escenario=esc, conjunto=r, modelo=mod, H=H))
            mask = sano[i_p:]
            c = calidad(y[i_p:], q[i_p - t0:], mask)
            c["variable"] = MONITOREADAS
            calid.append(c.assign(escenario=esc, conjunto=r, modelo=mod))

met = pd.DataFrame(metricas)
pf = pd.concat(fallas, ignore_index=True)
cal = pd.concat(calid, ignore_index=True)
met.to_csv(TAB / "metricas_por_conjunto.csv", index=False)
pf.to_csv(TAB / "deteccion_por_falla.csv", index=False)
cal.to_csv(TAB / "calidad_pronostico_por_conjunto.csv", index=False)
pd.concat(alertas_arr).to_csv(TAB / "alertas_por_arranque_base.csv.gz", index=False)

# ---------------------------------------------------------- resumen --------
COLS = ["tasa_falsos_negativos", "sensibilidad", "precision", "f1", "tasa_falsas_alarmas",
        "falsas_alarmas_por_mes", "alertas_tempranas", "alertas_post_falla",
        "anticipacion_media_arranques", "anticipacion_media_horas"]
filas = []
for (esc, H, mod), g in met.groupby(["escenario", "H", "modelo"]):
    fila = {"escenario": esc, "H": H, "modelo": mod, "conjuntos": len(g),
            "fallas": int(g.fallas.sum()), "falsos_negativos": int(g.falsos_negativos.sum())}
    for c in COLS:
        lo, hi = bootstrap_media(g[c].to_numpy(), exp["bootstrap"])
        fila[c] = g[c].mean()
        fila[c + "_de"] = g[c].std(ddof=1)
        fila[c + "_ic95"] = f"[{lo:.3f}; {hi:.3f}]"
    filas.append(fila)
resumen = pd.DataFrame(filas)
resumen.to_csv(TAB / "resumen_metricas.csv", index=False)

cal_res = (cal.groupby(["escenario", "modelo", "variable"])[["crps", "cobertura_98", "nitidez_98"]]
           .mean().reset_index())
ref = cal_res[cal_res.modelo == "arima"].set_index(["escenario", "variable"]).crps
cal_res["crps_relativo_arima"] = cal_res.apply(lambda f: f.crps / ref[(f.escenario, f.variable)], axis=1)
cal_res.to_csv(TAB / "calidad_pronostico.csv", index=False)

# ------------------------------------------- contraste de la hipótesis -----
hip = []
base = pf[(pf.escenario == "base") & (pf.H == H0)]
piv = base.pivot_table(index=["conjunto", "t_falla", "tipo"], columns="modelo", values="detectada").reset_index()
for mod in PRINCIPALES:
    if mod not in piv or "arima" not in piv:
        continue
    t = mcnemar_exacta(piv[mod].to_numpy(), piv["arima"].to_numpy())
    b = bootstrap_conjuntos(piv, mod, "arima", exp["bootstrap"])
    hip.append({"modelo": mod, "fallas_pareadas": len(piv),
                "tfn_modelo": 1 - piv[mod].mean(), "tfn_arima": 1 - piv["arima"].mean(), **t, **b})
for h, aj in zip(hip, holm([h["p_valor"] for h in hip], exp["alfa"])):
    h.update(aj)
    h["menor_tfn_que_arima"] = h["diferencia"] < 0
    h["apoya_hipotesis"] = bool(h["significativa"] and h["ic95_sup"] < 0 and h["menor_tfn_que_arima"])
hip = pd.DataFrame(hip)
hip.to_csv(TAB / "contraste_hipotesis.csv", index=False)

# Desagregación por tipo de falla (descriptiva) y sensibilidad.
por_tipo = (pf[pf.H == H0].groupby(["escenario", "modelo", "tipo"]).detectada
            .agg(fallas="size", detectadas="sum").reset_index())
por_tipo["tasa_falsos_negativos"] = 1 - por_tipo.detectadas / por_tipo.fallas
por_tipo.to_csv(TAB / "deteccion_por_tipo.csv", index=False)
orden = (resumen[resumen.H == H0].pivot(index="modelo", columns="escenario", values="tasa_falsos_negativos"))
orden.to_csv(TAB / "sensibilidad_tfn.csv")

# ---------------------------------------------------------- gráficos -------
mods = [m for m in MODELOS if m in met.modelo.unique()]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for a, esc in zip(ax, ESCENARIOS):
    s = met[(met.escenario == esc) & (met.H == H0)]
    a.boxplot([s[s.modelo == m].tasa_falsos_negativos for m in mods], tick_labels=[NOMBRE[m] for m in mods])
    a.set_title(f"Escenario {esc} (H = {H0})")
ax[0].set_ylabel("Tasa de falsos negativos por conjunto")
fig.tight_layout()
fig.savefig(FIG / "tfn_por_modelo.png", dpi=130)

fig, ax = plt.subplots(figsize=(8, 4.5))
for m in mods:
    s = resumen[(resumen.escenario == "base") & (resumen.modelo == m)].sort_values("H")
    ax.errorbar(s.H, s.tasa_falsos_negativos, yerr=s.tasa_falsos_negativos_de, marker="o", capsize=3, label=NOMBRE[m])
ax.set_xlabel("Ventana H (arranques)")
ax.set_ylabel("Tasa de falsos negativos")
ax.set_xticks(exp["horizontes"])
ax.legend()
ax.set_title("Sensibilidad al horizonte (escenario base; barras = desviación entre conjuntos)")
fig.tight_layout()
fig.savefig(FIG / "tfn_por_horizonte.png", dpi=130)

fig, ax = plt.subplots(figsize=(9, 4.5))
pt = por_tipo[por_tipo.escenario == "base"].pivot(index="tipo", columns="modelo", values="tasa_falsos_negativos")[mods]
pt.rename(columns=NOMBRE).plot.bar(ax=ax, rot=0)
ax.set_ylabel("Tasa de falsos negativos (H = 10)")
ax.set_title("Detección por tipo de falla (escenario base)")
fig.tight_layout()
fig.savefig(FIG / "tfn_por_tipo.png", dpi=130)

fig, ax = plt.subplots(figsize=(8, 5))
s = resumen[(resumen.escenario == "base") & (resumen.H == H0)]
for _, f in s.iterrows():
    ax.scatter(f.falsas_alarmas_por_mes, f.tasa_falsos_negativos, s=80)
    ax.annotate(NOMBRE[f.modelo], (f.falsas_alarmas_por_mes, f.tasa_falsos_negativos),
                textcoords="offset points", xytext=(6, 4))
ax.set_xlabel("Falsas alarmas por mes")
ax.set_ylabel("Tasa de falsos negativos")
ax.set_title("Compromiso entre falsos negativos y falsas alarmas (base, H = 10)")
fig.tight_layout()
fig.savefig(FIG / "compromiso_fn_fa.png", dpi=130)

# Ejemplo: pronósticos y alertas alrededor de una falla de prueba del conjunto 1.
datos, ep = cargar_conjunto(DATOS / "base", 1)
e0 = ep[ep.tramo == "prueba"].iloc[0]
var = {"F1": "corriente_arranque", "F2": "vel_rms_motor", "F3": "acel_rms_caja", "F4": "temp_aceite"}[e0.tipo]
j = MONITOREADAS.index(var)
a0, a1 = int(e0.t_falla) - 50, int(e0.t_falla) + 10
fig, ax = plt.subplots(len(mods), 1, figsize=(11, 2.3 * len(mods)), sharex=True)
for a, m in zip(ax, mods):
    z = np.load(RES / "pronosticos" / "base" / m / "conjunto_01.npz")
    q, t0 = z["cuantiles"], int(z["t_ini"])
    tt = np.arange(a0, a1)
    a.fill_between(tt, q[tt - t0, j, 0], q[tt - t0, j, -1], alpha=0.3, label="intervalo 98 %")
    a.plot(tt, q[tt - t0, j, 10], lw=0.8, label="mediana")
    a.plot(tt, datos[var].iloc[a0:a1], "k.", ms=3, label="observado")
    al = pd.concat(alertas_arr)
    al = al[(al.conjunto == 1) & (al.modelo == m) & (al.t >= a0) & (al.t < a1) & (al.alerta == 1)]
    a.plot(al.t, np.full(len(al), q[tt - t0, j, -1].max()), "rv", ms=5, label="alerta")
    a.axvspan(e0.t_falla - H0, e0.t_falla - 0.5, color="orange", alpha=0.15)
    a.axvline(e0.t_falla, color="r")
    a.set_ylabel(NOMBRE[m])
ax[0].legend(ncol=4, fontsize=7)
ax[0].set_title(f"Conjunto 1, falla {e0.tipo} en el arranque {e0.t_falla}: {var} (naranja = ventana H = 10)")
fig.tight_layout()
fig.savefig(FIG / "ejemplo_falla.png", dpi=130)

registrar("e7_analizar", exp, {"contraste": hip.to_dict("records"),
                               "resumen_base_H10": resumen[(resumen.escenario == "base") & (resumen.H == H0)]
                               [["modelo", "tasa_falsos_negativos", "falsas_alarmas_por_mes", "sensibilidad"]]
                               .to_dict("records")})
pd.set_option("display.width", 200)
print(resumen[resumen.H == H0][["escenario", "modelo", "fallas", "falsos_negativos", "tasa_falsos_negativos",
                                "precision", "falsas_alarmas_por_mes", "anticipacion_media_arranques"]].round(3))
print(hip.round(4).to_string())
print(cal_res[cal_res.escenario == "base"].groupby("modelo")[["crps_relativo_arima", "cobertura_98"]].mean().round(3))
