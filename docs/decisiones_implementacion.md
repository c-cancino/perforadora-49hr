# Decisiones de implementación y diferencias con el informe

El capítulo 4 dejó algunas decisiones **pendientes** con un criterio y una
etapa para resolverlas (Tabla de decisiones del diseño). Aquí se registra cómo
se resolvieron y qué detalles de implementación no estaban escritos en el
informe. Todas se fijaron **antes** de evaluar en el tramo de prueba.

## Decisiones pendientes que se resolvieron

| Decisión (Tabla 4.x del informe) | Etapa | Resolución |
|---|---|---|
| Forma y magnitud de la deriva, niveles nominales y ruido | E2–E3 | `configs/simulador.yaml` y `docs/ficha_parametros.md`; deriva cuadrática; magnitud final 4–5σ; verificado en E3 y congelado en `simulador-v1.0` |
| Número de configuraciones del presupuesto de ajuste | E5 | **8 configuraciones** por modelo entrenable (DeepAR, TFT, Chronos-2), sorteadas por búsqueda aleatoria del espacio de `configs/modelos/*.yaml`. Con ≈15–100 s por configuración, la búsqueda completa cabe en menos de una hora |
| Historia de contexto e hiperparámetros | E5 | Elegidos por CRPS en los arranques sanos de validación del conjunto 1 (`resultados/e5_busqueda/`) y usados sin cambios en los 10 conjuntos |
| Ventana W de las reglas determinísticas | E5 | Elegida entre 30, 60 y 120 con el mismo criterio |

## Detalles de implementación no descritos en el informe

1. **Computador.** El informe menciona una GPU RTX 2060. Los experimentos se
   ejecutaron en un PC del laboratorio de Informática de la UTEM con una
   **RTX 4090 de 24 GB** (ver `docs/entorno.md`). Todos los modelos usaron el
   mismo computador, por lo que la comparación de tiempos sigue siendo válida.
2. **ARIMA.** Órdenes (p, d, q) con p ≤ 3, d ≤ 1, q ≤ 2 por AIC en el tramo de
   entrenamiento, con constante cuando d = 0 (`statsmodels` SARIMAX). Los
   pronósticos a un paso de validación y prueba se obtienen con
   `results.apply()`, que mantiene fijos los parámetros estimados.
3. **DeepAR.** GluonTS (motor PyTorch), salida t de Student, sin reescalado
   interno (los datos ya vienen normalizados), rezagos 1 a 7 y sin rasgos de
   calendario (el tiempo se mide en arranques). La variable monitoreada entra
   como característica estática y las otras nueve variables rezagadas un
   arranque como covariables dinámicas. Cuantiles de 1000 trayectorias.
4. **TFT.** PyTorch Forecasting; una serie por variable monitoreada, las diez
   variables como entradas observadas, pérdida por cuantiles en los 21 niveles.
5. **Chronos-2.** `chronos-forecasting` 3.0, ajuste fino completo
   (`finetune_mode="full"`) desde `amazon/chronos-2`. Las seis monitoreadas
   como serie multivariada y las cuatro covariables como covariables pasadas.
6. **Reordenamiento de cuantiles.** TFT y Chronos-2 ajustado pueden entregar
   cuantiles cruzados (un cuantil menor que el anterior), porque la pérdida por
   cuantiles no lo impide. Se reordenan de menor a mayor (reordenamiento
   monótono; Chernozhukov, Fernández-Val y Galichon, 2010). Se aplica igual a
   todos los modelos y no cambia nada cuando ya vienen ordenados.
7. **CRPS.** Se calcula como el **doble** del promedio de la pérdida por
   cuantiles en la grilla de 21 niveles, para que quede en la escala del CRPS
   (la integral del CRPS equivale a dos veces la pérdida por cuantiles
   integrada). El factor no cambia la comparación ni el cociente respecto de
   ARIMA. La prueba `tests/test_evaluacion.py` lo contrasta con la expresión
   exacta de la normal de `properscoring` (diferencia menor al 10 %, por la
   grilla discreta).
8. **Alertas en el primer arranque de prueba.** La persistencia de dos
   arranques necesita la excedencia del arranque anterior; por eso las
   excedencias se calculan desde el inicio de validación y las métricas solo
   con los arranques de prueba.
9. **Alertas posteriores a una falla.** Se informan aparte las falsas alarmas
   de los **30 arranques** siguientes a cada falla (la deriva más larga posible),
   además de contarse como falsas alarmas.
10. **Arranques sanos para la calidad del pronóstico.** CRPS, cobertura y
    nitidez se calculan en los arranques de prueba sin deriva ni falla.
11. **Escenarios de sensibilidad.** Usan la normalización del escenario base y
    los modelos ya ajustados, sin reentrenar.
