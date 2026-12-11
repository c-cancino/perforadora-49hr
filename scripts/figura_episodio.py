"""Figura de un episodio de falla con el intervalo del 98 % de cada modelo.

Uso: CORRIDA=final python figura_episodio.py <conjunto> <t_falla>
Escribe <RES>/figuras/episodio_<conjunto>_<t_falla>.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import DATOS, RES
from perforadora.simulador import MONITOREADAS, cargar_conjunto

r, tf = int(sys.argv[1]), int(sys.argv[2])
datos, ep = cargar_conjunto(DATOS / "base", r)
e = ep[ep.t_falla == tf].iloc[0]
var = {"F1": "corriente_arranque", "F2": "vel_rms_motor", "F3": "acel_rms_caja", "F4": "temp_aceite"}[e.tipo]
j = MONITOREADAS.index(var)
tt = np.arange(tf - 45, tf + 8)
al = pd.read_csv(RES / "tablas" / "alertas_por_arranque_base.csv.gz")
nombres = {"arima": "ARIMA", "deepar": "DeepAR", "tft": "TFT", "chronos2": "Chronos-2", "reglas": "Reglas"}
fig, axs = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
for ax, m in zip(axs, nombres):
    z = np.load(RES / "pronosticos" / "base" / m / f"conjunto_{r:02d}.npz")
    q, t0 = z["cuantiles"], int(z["t_ini"])
    ax.fill_between(tt, q[tt - t0, j, 0], q[tt - t0, j, -1], color="tab:blue", alpha=.2, label="Intervalo del 98 %")
    ax.plot(tt, q[tt - t0, j, 10], color="tab:blue", lw=1, ls="--", label="Mediana")
    ax.plot(tt, datos[var].iloc[tt].values, "k.", ms=4, label="Observación")
    ax.axvspan(tf - 10, tf, color="orange", alpha=.15)
    ax.axvline(tf, color="red", lw=1)
    a = al[(al.conjunto == r) & (al.modelo == m) & (al.alerta == 1) & al.t.between(tt[0], tt[-1])].t
    for t in a:
        ax.axvline(t, color="red", lw=.8, ls=":")
    ax.set_ylabel(nombres[m])
axs[0].legend(loc="upper left", fontsize=8, ncol=3)
axs[-1].set_xlabel(f"Arranque (conjunto {r}, falla {e.tipo} en t = {tf}, deriva de {e.D} arranques; {var})")
fig.tight_layout()
out = RES / "figuras" / f"episodio_{r}_{tf}.png"
fig.savefig(out, dpi=150)
print("escrito", out)
