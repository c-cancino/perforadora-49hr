# Mantenimiento predictivo en el arranque de la perforadora 49HR

Código, datos y resultados del proyecto del curso **Metodología de la
Investigación en Ciencia de Datos** (UTEM, 2026): comparación de los modelos
de pronóstico probabilístico **Chronos-2**, **DeepAR** y **Temporal Fusion
Transformer (TFT)** frente a un modelo **ARIMA** de referencia en la detección
anticipada de fallas incipientes en el arranque de una perforadora eléctrica
rotativa 49HR, con datos sintéticos multivariados.

> **Advertencia.** Todos los datos son sintéticos y los resultados son válidos
> solo respecto del simulador. No deben usarse para decidir el mantenimiento de
> un equipo real sin una validación previa con datos de operación.

## Pregunta e hipótesis

¿Qué diferencias de desempeño presentan Chronos-2, DeepAR y TFT frente a ARIMA
en la detección anticipada de fallas incipientes en el arranque, en términos de
detección, falsas alarmas y anticipación?

**Hipótesis:** cada uno de los tres modelos detecta las fallas con una tasa de
falsos negativos menor que la de ARIMA, con una ventana de H = 10 arranques.

Los resultados principales (corrida final) están en
[`resultados/corrida_final/RESULTADOS.md`](resultados/corrida_final/RESULTADOS.md);
los de la corrida 1, en [`resultados/RESULTADOS.md`](resultados/RESULTADOS.md).

## Diseño (resumen del capítulo 4 del informe)

- **Unidad de observación:** el arranque. Diez variables por arranque: seis
  monitoreadas (corriente de arranque, temperatura de devanados, temperatura y
  presión del aceite, velocidad RMS en los apoyos del motor y aceleración RMS
  en la caja reductora) y cuatro covariables (voltaje en barras, temperatura de
  la sala, hierro y viscosidad del aceite, estas dos cada 125 h).
- **Datos:** R = 10 conjuntos de 12 meses (≈2200 arranques cada uno), con 8
  fallas por conjunto (0 en entrenamiento, 2 en validación, 6 en prueba) de
  cuatro tipos (F1 eléctrica/térmica, F2 mecánica del motor, F3 rodamiento o
  engranaje, F4 lubricación), precedidas por derivas progresivas de 5 a 30
  arranques.
- **Partición temporal:** meses 1–8 entrenamiento, 9–10 validación, 11–12 prueba.
- **Pronóstico a un paso:** para cada arranque t, cada modelo recibe la historia
  hasta t−1 y entrega 21 cuantiles (0,01; 0,05; …; 0,95; 0,99) de las seis
  variables monitoreadas.
- **Alerta:** la observación queda fuera del intervalo del 98 % (cuantiles 0,01
  y 0,99) en una misma variable en dos arranques consecutivos.
- **Conteo:** una falla se detecta si hay al menos una alerta en los H arranques
  previos (H = 5, 10 y 20; base 10).
- **Contraste:** prueba de McNemar exacta sobre las 60 fallas de prueba
  pareadas, corrección de Holm (α = 0,05) e intervalo bootstrap del 95 % por
  conjuntos de datos.
- **Sensibilidad:** escenarios con derivas de la mitad de magnitud y con ruido
  del doble, reutilizando los modelos ajustados.

## Estructura

```
configs/
  simulador.yaml          parámetros del simulador (ficha: docs/ficha_parametros.md)
  experimento.yaml        semillas, presupuesto de ajuste, horizontes, α
  modelos/*.yaml          espacio de búsqueda de cada modelo (fijado antes de E5)
src/perforadora/
  simulador.py            simulador del arranque (E2)
  datos.py                partición temporal, normalización y grilla de cuantiles (E4)
  modelos/                ARIMA, DeepAR, TFT, Chronos-2 y reglas determinísticas
  evaluacion.py           regla de alerta, reglas de conteo, CRPS, cobertura y nitidez
  estadistica.py          McNemar, Holm y bootstrap por conjuntos
  registro.py             bitácora de corridas (configuración + commit + resultados)
scripts/                  una etapa del procedimiento por script (E2 a E7) y x_exploratorios.py
tests/                    pruebas del simulador y del instrumento de evaluación
datos/                    conjuntos generados (base, deriva_mitad, ruido_doble) + manifiesto con hashes
resultados/
  verificacion/           lista de verificación y gráficos de control del simulador (E3)
  e5_busqueda/            configuraciones evaluadas y elegidas por modelo
  pronosticos/            cuantiles de validación y prueba por escenario, modelo y conjunto
  tablas/, figuras/       métricas, contraste de la hipótesis y gráficos
  corridas/               bitácora: un archivo por corrida, nunca se sobrescribe
docs/                     entorno, ficha de parámetros, registro de supuestos y decisiones
```

## Cómo reproducir

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests                    # instrumento de evaluación
cd scripts
../.venv/bin/python e2_simular.py                   # E2: datos + comprobación de hashes
../.venv/bin/python e3_verificar.py                 # E3: verificación del simulador
../.venv/bin/python e4_comprobar_formatos.py        # E4: mismos valores en los 4 formatos
../.venv/bin/python e5_buscar_hiperparametros.py    # E5: búsqueda en el conjunto 1 (validación)
../.venv/bin/python e6_ejecutar.py                  # E5–E6: ajuste por conjunto y pronósticos
../.venv/bin/python e7_analizar.py                  # E6: métricas, hipótesis y gráficos
```

Las etapas siguen la Tabla de procedimiento del informe (E1 a E6). El
simulador quedó congelado en la etiqueta `simulador-v1.0` antes de entrenar
cualquier modelo. Las diferencias de implementación respecto del texto del
informe están en [`docs/decisiones_implementacion.md`](docs/decisiones_implementacion.md).

## Equipo

Proyecto grupal del curso, desarrollado por David Alvear Luengo, Claudia Cancino Quiroz y
Francisco Provoste Candia; profesor Michael Miranda.
