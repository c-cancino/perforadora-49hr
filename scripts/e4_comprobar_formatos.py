"""E4. Comprueba que los cuatro formatos (statsmodels, GluonTS, PyTorch Forecasting y
chronos-forecasting) entregan a cada modelo exactamente los mismos valores."""
import numpy as np

from comun import DATOS
from perforadora.datos import preparar
from perforadora.modelos import chronos2, deepar, tft
from perforadora.registro import registrar
from perforadora.simulador import VARIABLES, cargar_conjunto

resultados = {}
for esc in ["base", "deriva_mitad", "ruido_doble"]:
    for r in range(1, 11):
        datos, _ = cargar_conjunto(DATOS / esc, r)
        base, _ = cargar_conjunto(DATOS / "base", r)
        norm_base = preparar(base)
        p = preparar(datos, (norm_base.media, norm_base.desv) if esc != "base" else None)
        X = p.X
        # Partición temporal sin mezcla y normalización solo con entrenamiento.
        assert p.i_val < p.i_prueba < p.T
        assert (datos.tramo.iloc[:p.i_val] == "entrenamiento").all()
        if esc == "base":
            assert np.allclose(X[:p.i_val].mean(0), 0, atol=1e-9)
        L = deepar.covariables_rezagadas(p)
        for t in (p.i_val, p.i_prueba, p.T - 1):
            for k, j in enumerate(p.idx_mon):
                # ARIMA recibe X[:t, j]; DeepAR, la misma serie y las demás rezagadas.
                e = deepar.entrada(p, k, t, L)
                assert np.array_equal(e["target"], X[:t, j].astype(np.float32))
                otras = [i for i in range(10) if i != j]
                assert np.array_equal(e["feat_dynamic_real"][:, 1:], X[:t, otras].T.astype(np.float32))
            c = chronos2.entrada(p, 0, t)
            assert np.array_equal(c["target"], X[:t, p.idx_mon].T.astype(np.float32))
            for v, i in zip(["voltaje_barras", "temp_sala", "hierro_aceite", "viscosidad_40"], p.idx_cov):
                assert np.array_equal(c["past_covariates"][v], X[:t, i].astype(np.float32))
        largo = tft.formato_largo(p, p.T)
        for k, j in enumerate(p.idx_mon):
            sub = largo[largo.serie == largo.serie.unique()[k]]
            assert np.array_equal(sub.valor.to_numpy(), X[:, j])
            assert np.array_equal(sub[[f"x_{v}" for v in VARIABLES]].to_numpy(), X)
        resultados[f"{esc}_{r:02d}"] = "idénticos"
    print(esc, "ok")

# TFT: los tensores internos del TimeSeriesDataSet coinciden con la matriz (sin reescalado).
datos, _ = cargar_conjunto(DATOS / "base", 1)
p = preparar(datos)
ds = tft.construir_dataset(p, 30)
x, _ = ds[0]
nombres = ds.reals
enc = x["x_cont"].numpy()
# Primera ventana: 30 arranques de contexto + 1 pronosticado; las columnas x_* son comunes a todas las series.
for i, v in enumerate(VARIABLES):
    assert np.allclose(enc[:, nombres.index(f"x_{v}")], p.X[:31, i], atol=1e-6)
print("TFT interno ok")
registrar("e4_comprobar_formatos", {}, resultados)
