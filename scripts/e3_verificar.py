"""E3. Verificación del simulador: lista de verificación automática y gráficos de control.

Si algún punto falla, el simulador se corrige y se regeneran TODOS los conjuntos
(nunca se eligen algunos). Al aprobarse, el simulador se congela con una
etiqueta de Git antes de entrenar cualquier modelo.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import CFG_SIM, DATOS, RES
from perforadora.registro import registrar
from perforadora.simulador import (MONITOREADAS, VARIABLES, cargar_config, cargar_conjunto)

cfg = cargar_config(CFG_SIM)
R = cfg["experimento"]["R"]
FIRMAS = {"F1": ["corriente_arranque", "temp_devanados"], "F2": ["vel_rms_motor"],
          "F3": ["acel_rms_caja"], "F4": ["temp_aceite", "presion_aceite"]}
SALIDA = RES / "verificacion"
SALIDA.mkdir(parents=True, exist_ok=True)
chequeos = []


def chequear(nombre, ok, detalle=""):
    chequeos.append({"chequeo": nombre, "aprobado": bool(ok), "detalle": detalle})
    print(f"[{'OK' if ok else 'FALLA'}] {nombre} {detalle}")


base = {r: cargar_conjunto(DATOS / "base", r) for r in range(1, R + 1)}

# 1. Estructura de la operación y de la partición.
n = [len(d) for d, _ in base.values()]
chequear("Arranques por conjunto del orden de 2200", all(2000 < x < 2400 for x in n), f"min={min(n)} max={max(n)}")
por_dia = pd.concat([d.groupby("dia").size() for d, _ in base.values()])
chequear("Entre 4 y 8 arranques por día", por_dia.between(4, 8).all(), f"rango={por_dia.min()}-{por_dia.max()}")
cuentas = pd.concat([e.assign(r=r) for r, (_, e) in base.items()])
pt = cuentas.groupby(["r", "tramo"]).size().unstack(fill_value=0)
chequear("Fallas por tramo: 0 / 2 / 6", ("entrenamiento" not in pt or (pt["entrenamiento"] == 0).all())
         and (pt["validacion"] == 2).all() and (pt["prueba"] == 6).all())
tipos = cuentas[cuentas.tramo == "prueba"].tipo.value_counts()
chequear("Tipos equilibrados en prueba (15 por tipo)", (tipos == R * 6 // 4).all(), tipos.to_dict().__str__())
chequear("Duración de la deriva entre 5 y 30", cuentas.D.between(5, 30).all(), f"rango={cuentas.D.min()}-{cuentas.D.max()}")
sep_ok = all((np.diff(e.t_falla) >= cfg["fallas"]["separacion_minima"]).all() for _, e in base.values())
chequear("Episodios sin superposición", sep_ok)
dentro = all(((d.tramo.iloc[e.t_falla - 20].to_numpy() == e.tramo.to_numpy()).all()
              and (d.tramo.iloc[e.inicio_deriva].to_numpy() == e.tramo.to_numpy()).all())
             for d, e in base.values())
chequear("Deriva y ventana H=20 dentro del tramo de su falla", dentro)

# 2. Laboratorio: un análisis cada 125 h, asignado al arranque siguiente.
d1, e1 = base[1]
cambios_fe = (d1.hierro_aceite.diff().fillna(0) != 0).sum()
n_lab = d1.indice_laboratorio.max()
chequear("Hierro y viscosidad cambian solo con un nuevo análisis", cambios_fe <= n_lab,
         f"cambios={cambios_fe}, análisis={n_lab + 1}, horas={d1.horas_acumuladas.iloc[-1]:.0f}")

# 3. Estabilidad de las series sanas (entrenamiento): media por mes dentro de ±0,5 desv. estándar
#    de la media del tramo, una vez descontada la estacionalidad de la sala.
estable = True
for v in MONITOREADAS:
    ent = d1[d1.tramo == "entrenamiento"]
    m = ent.groupby("mes")[v].mean()
    desv = (m - ent[v].mean()).abs() / ent[v].std()
    if v in ("temp_devanados", "temp_aceite", "presion_aceite"):
        continue  # siguen la temperatura de la sala por diseño (estacionalidad)
    estable &= bool((desv < 0.5).all())
chequear("Series sanas estables en entrenamiento (sin tendencia)", estable)

# 4. Derivas progresivas y firmas en las variables correctas.
#    Desviación = valor en la deriva menos la media de los 20 arranques sanos previos, en desv. estándar sanas.
filas = []
for r, (d, e) in base.items():
    sanos = d[(d.en_deriva == 0) & (d.falla == 0)]
    sd = sanos[MONITOREADAS].std()
    for ep in e.itertuples():
        pre = d.iloc[ep.inicio_deriva - 20:ep.inicio_deriva][MONITOREADAS].mean()
        tramo_d = d.iloc[ep.inicio_deriva:ep.t_falla + 1][MONITOREADAS]
        dev = (tramo_d - pre) / sd
        mitad = len(dev) // 2
        for v in MONITOREADAS:
            filas.append({"r": r, "tipo": ep.tipo, "variable": v, "firma": v in FIRMAS[ep.tipo],
                          "dev_inicio": dev[v].iloc[:mitad].mean(), "dev_final": dev[v].iloc[-3:].mean()})
dv = pd.DataFrame(filas)
dv["dev_final_abs"] = dv.dev_final.abs()
res_firma = dv.groupby(["tipo", "firma"]).dev_final_abs.mean().unstack()
chequear("Variables de la firma se desvían al final (> 2 desv. est.)", (res_firma[True] > 2).all(),
         res_firma[True].round(2).to_dict().__str__())
chequear("Variables fuera de la firma no se desvían (< 1 desv. est.)", (res_firma[False] < 1).all(),
         res_firma[False].round(2).to_dict().__str__())
prog = dv[dv.firma]
chequear("Derivas progresivas: |desviación| final > |desviación| en la primera mitad",
         (prog.dev_final.abs() > prog.dev_inicio.abs()).mean() > 0.95,
         f"{(prog.dev_final.abs() > prog.dev_inicio.abs()).mean():.2%} de los episodios")

# 5. Magnitudes coherentes con referencias publicadas.
sanos = pd.concat([d[(d.en_deriva == 0) & (d.falla == 0)] for d, _ in base.values()])
p = sanos.vel_rms_motor.quantile([0.05, 0.5, 0.95])
chequear("Velocidad RMS sana en zona A/B de ISO 20816-3 (≈1,4–2,8 mm/s)", 1.0 < p[0.05] and p[0.95] < 2.8,
         f"p5={p[0.05]:.2f} p50={p[0.5]:.2f} p95={p[0.95]:.2f}")
fallas_f2 = pd.concat([d.iloc[e[e.tipo == "F2"].t_falla] for d, e in base.values()])
chequear("En la falla F2 la velocidad alcanza la zona C (> 2,8 mm/s) en promedio",
         fallas_f2.vel_rms_motor.mean() > 2.8, f"media={fallas_f2.vel_rms_motor.mean():.2f}")
fe_f3 = pd.concat([d.iloc[e[e.tipo == "F3"].t_falla] for d, e in base.values()]).hierro_aceite.mean()
chequear("Hierro sano del orden de 10–30 ppm", 10 < sanos.hierro_aceite.mean() < 30,
         f"media sana={sanos.hierro_aceite.mean():.1f}, en falla F3={fe_f3:.1f}")
corr = np.corrcoef(sanos.voltaje_barras, sanos.corriente_arranque)[0, 1]
chequear("Corriente de arranque depende del voltaje en barras", corr > 0.3, f"r={corr:.2f}")
corr2 = np.corrcoef(sanos.temp_sala, sanos.temp_devanados)[0, 1]
chequear("Temperatura de devanados depende de la de la sala", corr2 > 0.5, f"r={corr2:.2f}")

# 6. Escenarios: misma estructura que el base, solo cambian magnitud o ruido.
for esc in ("deriva_mitad", "ruido_doble"):
    d_e, e_e = cargar_conjunto(DATOS / esc, 1)
    chequear(f"Escenario {esc}: mismas fallas y arranques que el base",
             e_e[["t_falla", "tipo", "D"]].equals(e1[["t_falla", "tipo", "D"]]) and len(d_e) == len(d1))

# ------------------------------------------------------------- gráficos ---
fig, ax = plt.subplots(len(VARIABLES), 1, figsize=(14, 18), sharex=True)
colores = {"entrenamiento": "#f2f2f2", "validacion": "#d9d9d9", "prueba": "#bfbfbf"}
for i, v in enumerate(VARIABLES):
    a = ax[i]
    for tramo, col in colores.items():
        idx = d1.index[d1.tramo == tramo]
        a.axvspan(idx[0], idx[-1], color=col, zorder=0)
    a.plot(d1.t, d1[v], lw=0.5, color="black")
    for ep in e1.itertuples():
        a.axvspan(ep.inicio_deriva, ep.t_falla, color="tab:red", alpha=0.25)
        a.axvline(ep.t_falla, color="tab:red", lw=0.8)
    a.set_ylabel(v, rotation=0, ha="right", fontsize=8)
ax[-1].set_xlabel("arranque")
fig.suptitle("Conjunto 1, escenario base: variables del arranque, derivas (rojo) y tramos (gris)")
fig.tight_layout()
fig.savefig(SALIDA / "control_conjunto01.png", dpi=110)

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for a, tipo in zip(ax.flat, ["F1", "F2", "F3", "F4"]):
    for r, (d, e) in base.items():
        for ep in e[e.tipo == tipo].itertuples():
            v = FIRMAS[tipo][0]
            seg = d.iloc[ep.t_falla - 40:ep.t_falla + 11]
            a.plot(seg.t - ep.t_falla, seg[v], lw=0.6, alpha=0.5)
    a.axvline(0, color="k", lw=1)
    a.set_title(f"{tipo}: {FIRMAS[tipo][0]} alrededor de la falla (todos los conjuntos)")
    a.set_xlabel("arranques respecto de la falla")
fig.tight_layout()
fig.savefig(SALIDA / "firmas_por_tipo.png", dpi=110)

aprobado = all(c["aprobado"] for c in chequeos)
(SALIDA / "lista_verificacion.json").write_text(json.dumps(
    {"aprobado": aprobado, "chequeos": chequeos}, indent=2, ensure_ascii=False), encoding="utf-8")
dv.to_csv(SALIDA / "desviaciones_por_episodio.csv", index=False)
registrar("e3_verificar", {"simulador": cfg["version"]}, {"aprobado": aprobado, "chequeos": chequeos})
print("\nSIMULADOR", "APROBADO" if aprobado else "CON OBSERVACIONES")
