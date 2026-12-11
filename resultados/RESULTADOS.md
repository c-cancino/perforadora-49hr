# Resultados (corrida 1)

> **Los resultados principales son los de la corrida final:** ver
> [`corrida_final/RESULTADOS.md`](corrida_final/RESULTADOS.md). Este archivo
> documenta la corrida 1 (8 configuraciones por modelo).

Ejecución completa del protocolo del capítulo 4: 10 conjuntos de datos, 5
modelos (ARIMA, DeepAR, TFT, Chronos-2 y reglas determinísticas), 3 escenarios
y 3 ventanas H. Todos los números provienen de `resultados/tablas/` y se
regeneran con `scripts/e7_analizar.py`. Son válidos **solo respecto del
simulador** (validez interna).

## 1. Configuraciones elegidas en validación (E5)

Búsqueda aleatoria de 8 configuraciones por modelo entrenable en el conjunto 1,
según el CRPS de los arranques sanos de validación (`resultados/e5_busqueda/`).

| Modelo | Configuración elegida | CRPS validación (normalizado) | Ajuste medio por conjunto |
|---|---|---|---|
| ARIMA | órdenes por AIC por variable: (3,0,2), (1,1,1), (3,1,1), (2,0,1), (2,0,0), (1,0,0) | 0,384 | 21 s |
| DeepAR | contexto 60, 1 capa, 40 unidades, dropout 0, lr 3·10⁻⁴ | 0,415 | 26 s |
| TFT | contexto 30, hidden 32, 1 cabeza, hidden continuo 16, dropout 0,1, lr 10⁻³ | 0,383 | 44 s |
| Chronos-2 | contexto 60, ajuste fino completo, lr 10⁻⁶, 1000 pasos | 0,392 | 50 s |
| Reglas | W = 120 arranques | 0,464 | — |

## 2. Contraste de la hipótesis (H = 10, escenario base)

60 fallas de prueba pareadas (6 por conjunto × 10 conjuntos). Prueba de McNemar
exacta, corrección de Holm (α = 0,05) e IC 95 % bootstrap de la diferencia de
tasas de falsos negativos (TFN) remuestreando conjuntos completos.

| Modelo vs ARIMA | TFN modelo | TFN ARIMA | Solo el modelo detecta | Solo ARIMA detecta | p (Holm) | Diferencia [IC 95 %] | ¿Apoya la hipótesis? |
|---|---|---|---|---|---|---|---|
| DeepAR | 0,167 | 0,383 | 14 | 1 | 0,002 | −21,7 pp [−36,7; −6,7] | **Sí** |
| TFT | 0,217 | 0,383 | 10 | 0 | 0,002 | −16,7 pp [−25,0; −10,0] | **Sí** |
| Chronos-2 | 0,750 | 0,383 | 0 | 22 | < 0,001 | +36,7 pp [+21,7; +51,7] | **No** (significativamente peor) |

**Conclusión:** la hipótesis se apoya para DeepAR y TFT y se rechaza para
Chronos-2, que tiene una tasa de falsos negativos significativamente **mayor**
que ARIMA. Ninguna diferencia alcanza los 25 puntos porcentuales que el grupo
definió como relevantes salvo la de Chronos-2 (en contra); la de DeepAR se
acerca (21,7 pp).

## 3. Métricas de detección (escenario base, H = 10)

Promedio entre los 10 conjuntos; IC 95 % bootstrap en `resumen_metricas.csv`.

| Modelo | TFN [IC 95 %] | Precisión | F1 | Falsas alarmas/mes [IC 95 %] | Anticipación media (arranques / horas) |
|---|---|---|---|---|---|
| ARIMA | 0,383 [0,27; 0,50] | 0,66 | 0,62 | 1,9 [1,6; 2,3] | 3,7 / 9,0 h |
| DeepAR | 0,167 [0,08; 0,25] | 0,47 | 0,59 | **10,8** [8,0; 13,7] | 5,3 / 13,2 h |
| TFT | 0,217 [0,12; 0,32] | **0,80** | 0,78 | 2,0 [1,3; 2,7] | 4,1 / 10,0 h |
| Chronos-2 | 0,750 [0,62; 0,88] | 0,71 | 0,33 | 0,3 [0,1; 0,6] | 4,3 / 10,6 h |
| Reglas (referencia) | **0,117** [0,05; 0,18] | 0,77 | **0,82** | 3,2 [2,1; 4,5] | 4,9 / 12,1 h |

Lectura conjunta (criterios de la sección 4.2.1):

- **TFT** es la mejora más clara frente a ARIMA: menos falsos negativos con el
  mismo nivel de falsas alarmas (≈2 por mes) y la mejor precisión.
- **DeepAR** tiene la menor TFN de los tres modelos, pero a costa de 5,7 veces
  más falsas alarmas que ARIMA. Su cobertura empírica es 0,937 (bajo el 0,98
  nominal): sus intervalos son demasiado estrechos, por lo que parte de su
  ventaja en detección se explica por una mala calibración y no solo por un
  mejor pronóstico.
- **Chronos-2** pronostica bien (CRPS similar a ARIMA y cobertura 0,980), pero
  detecta mal: su pronóstico **sigue a la deriva** a medida que aparece en el
  contexto, de modo que la observación rara vez sale del intervalo (ver
  `figuras/ejemplo_falla.png`). Un buen pronóstico no implica una buena
  detección por residuos.
- Las **reglas determinísticas** (media ± 2,33 DE de los últimos 120 arranques)
  obtienen la menor TFN con 3,2 falsas alarmas por mes. Como su ventana larga
  no se adapta a la deriva, la deriva sale de su rango antes.

## 4. Calidad del pronóstico (arranques sanos de prueba, escenario base)

| Modelo | CRPS relativo a ARIMA | Cobertura 98 % | Nitidez media |
|---|---|---|---|
| ARIMA | 1,000 | 0,975 | 40,2 |
| TFT | 1,006 | 0,976 | 40,8 |
| Chronos-2 | 1,040 | 0,980 | 44,4 |
| DeepAR | 1,145 | 0,937 | 39,2 |
| Reglas | 1,253 | 0,984 | 52,1 |

(La nitidez es el ancho medio del intervalo del 98 %, promediado entre las seis
variables en sus unidades; el detalle por variable está en `calidad_pronostico.csv`.)

## 5. Desagregación por tipo de falla (TFN, base, H = 10; 15 fallas por tipo)

| Modelo | F1 eléctrica/térmica | F2 mecánica (1 variable) | F3 rodamiento/engranaje | F4 lubricación |
|---|---|---|---|---|
| ARIMA | 0,667 | 0,267 | 0,133 | 0,467 |
| DeepAR | 0,333 | 0,200 | 0,067 | 0,067 |
| TFT | 0,400 | 0,267 | 0,133 | 0,067 |
| Chronos-2 | 0,933 | 0,533 | 0,733 | 0,800 |
| Reglas | 0,133 | 0,133 | 0,133 | 0,067 |

La ventaja de DeepAR y TFT sobre ARIMA se concentra en **F1 y F4**, las fallas
que afectan a dos variables monitoreadas a la vez; en **F2** (una sola
variable) TFT empata con ARIMA y DeepAR mejora poco. Esto es coherente con el
mecanismo propuesto en la sección 3.2 para la hipótesis.

## 6. Sensibilidad al horizonte H (base)

| Modelo | H = 5 | H = 10 | H = 20 |
|---|---|---|---|
| ARIMA | 0,417 | 0,383 | 0,383 |
| DeepAR | 0,200 | 0,167 | 0,133 |
| TFT | 0,217 | 0,217 | 0,217 |
| Chronos-2 | 0,850 | 0,750 | 0,750 |
| Reglas | 0,133 | 0,117 | 0,100 |

El orden de los modelos no cambia con H.

## 7. Sensibilidad a los supuestos del simulador (H = 10)

| Modelo | TFN base | TFN deriva a la mitad | TFN ruido doble | Falsas alarmas/mes con ruido doble |
|---|---|---|---|---|
| ARIMA | 0,383 | 0,733 | 0,033 | 45,1 |
| DeepAR | 0,167 | 0,417 | 0,000 | 64,3 |
| TFT | 0,217 | 0,683 | 0,000 | 54,6 |
| Chronos-2 | 0,750 | 0,900 | 0,900 | 0,5 |
| Reglas | 0,117 | 0,500 | 0,467 | 3,6 |

- **Deriva a la mitad:** todos detectan menos. DeepAR y TFT siguen por debajo
  de ARIMA y Chronos-2 sigue siendo el peor: el orden frente a ARIMA se
  mantiene, por lo que esa conclusión es robusta a este supuesto.
- **Ruido doble:** ARIMA, DeepAR y TFT (ajustados con el ruido base y sin
  reentrenar) quedan con intervalos demasiado estrechos (cobertura ≈0,72–0,76):
  alertan casi siempre, por lo que su TFN cercana a cero **no es una detección
  útil** (45 a 64 falsas alarmas por mes). Chronos-2 y las reglas, que estiman
  la variabilidad con la historia reciente, mantienen la cobertura cerca del
  98 %. En este escenario la conclusión sobre la hipótesis **depende del
  supuesto de ruido**: la comparación de TFN pierde sentido sin mirar las
  falsas alarmas.

## 8. Figuras

- `figuras/tfn_por_modelo.png`: TFN por conjunto, por modelo y escenario.
- `figuras/tfn_por_horizonte.png`: sensibilidad a H.
- `figuras/tfn_por_tipo.png`: detección por tipo de falla.
- `figuras/compromiso_fn_fa.png`: falsos negativos frente a falsas alarmas.
- `figuras/ejemplo_falla.png`: intervalos, observaciones y alertas de los cinco
  modelos alrededor de una falla F3 (muestra cómo Chronos-2 sigue a la deriva).
- `verificacion/control_conjunto01.png` y `verificacion/firmas_por_tipo.png`:
  gráficos de control del simulador (E3).

## 9. Limitaciones

Los resultados dependen de los supuestos del simulador (`docs/registro_supuestos.md`),
en especial de la forma de la deriva y del nivel de ruido. Las fallas de
prueba son más frecuentes que en una operación real, por lo que la precisión y
el F1 solo se interpretan de forma comparativa. Los hiperparámetros se eligieron
en un solo conjunto. McNemar supone fallas independientes; por eso cada
diferencia se acompaña del intervalo bootstrap por conjuntos, y ambas
condiciones se cumplen en las tres comparaciones principales.

---

# Análisis exploratorios (no confirmatorios)

Definidos **después** de ver los resultados principales, por lo que no
reemplazan ni modifican el contraste de la hipótesis: sirven para interpretar
los resultados y proponer trabajo futuro. Script: `scripts/x_exploratorios.py`;
tabla completa: `exploratorio/resumen_exploratorio.csv`. Mismas semillas, mismos
datos y mismo simulador congelado.

## X1. Chronos-2 sin ajuste fino (zero-shot)

| Variante | TFN | Falsas alarmas/mes | Cobertura 98 % |
|---|---|---|---|
| Chronos-2 ajustado (principal, contexto 60) | 0,750 | 0,30 | 0,980 |
| Zero-shot, contexto 30 | 0,967 | 0,00 | 0,986 |
| Zero-shot, contexto 60 | 0,817 | 0,20 | 0,980 |
| Zero-shot, contexto 120 | 0,700 | 0,20 | 0,979 |
| Zero-shot, contexto 512 | 0,683 | 0,35 | 0,979 |
| ARIMA (referencia) | 0,383 | 1,90 | 0,975 |

Con más historia de contexto Chronos-2 detecta algo mejor, porque se adapta
menos a la deriva reciente, pero todas las variantes siguen por encima de ARIMA
(diferencia de +30 a +58 pp; `exploratorio/x1_vs_arima.csv`). El mal desempeño
de Chronos-2 **no se debe al ajuste fino ni a un contexto mal elegido**: es
propio de usar un modelo que se adapta tan rápido a la historia reciente para
detectar derivas por residuos.

## X2. Ruido doble con modelos reentrenados

| Modelo | Sin reentrenar: TFN / FA mes / cobertura | Reentrenado: TFN / FA mes / cobertura |
|---|---|---|
| ARIMA | 0,033 / 45,1 / 0,757 | 0,667 / 1,1 / 0,977 |
| DeepAR | 0,000 / 64,3 / 0,724 | 0,300 / 13,5 / 0,916 |
| TFT | 0,000 / 54,6 / 0,744 | 0,717 / 0,6 / 0,978 |
| Chronos-2 | 0,900 / 0,5 / 0,978 | 0,867 / 0,2 / 0,980 |
| Reglas | 0,467 / 3,6 / 0,980 | 0,467 / 3,6 / 0,980 |

Al reentrenar con el ruido real del escenario, los intervalos recuperan la
calibración (cobertura ≈0,98) y las falsas alarmas vuelven a niveles útiles.
Con el doble de ruido la deriva es más difícil de distinguir y todos detectan
menos. La ventaja de TFT sobre ARIMA desaparece (0,717 frente a 0,667), y
DeepAR mantiene la menor TFN, de nuevo con muchas falsas alarmas. **La
ventaja de los modelos multivariados depende del nivel de ruido**, lo que
delimita la conclusión principal (objetivo 5).

## X3. Reglas de alerta alternativas

![compromiso](exploratorio/x3_compromiso_reglas_alerta.png)

Cada curva une los cinco resultados de un modelo con distintas reglas de alerta
(intervalo del 90 % o del 98 %; persistencia 1, 2 o 3). El círculo negro es la
regla principal. Comparar en la misma curva permite ver los modelos **con el
mismo nivel de falsas alarmas**:

- **TFT** queda por debajo de ARIMA en toda la zona de pocas falsas alarmas
  (menos de ≈5 por mes): su ventaja **no depende de la regla de alerta**.
- **DeepAR** queda a la derecha de ARIMA: con el mismo número de falsas
  alarmas, ARIMA detecta igual o más (por ejemplo, ARIMA con 90 % y
  persistencia 2 tiene TFN 0,033 con 10,9 falsas alarmas/mes, frente a 0,167 con
  10,8 de DeepAR en la regla principal). La ventaja de DeepAR en el contraste
  principal se explica sobre todo por sus intervalos más estrechos (cobertura
  0,937).
- **Chronos-2** solo alcanza TFN bajas con reglas más sensibles (0,15 con 10
  falsas alarmas/mes), sin superar a ARIMA con el mismo número de falsas alarmas.
- Las **reglas determinísticas** tienen el mejor compromiso en todo el rango.

## Síntesis para la discusión

1. La hipótesis se apoya para TFT de la forma más sólida: menos falsos
   negativos que ARIMA con las mismas falsas alarmas y con cualquier regla de
   alerta, en el escenario base y con la mitad de la deriva.
2. Para DeepAR se apoya estadísticamente, pero su ventaja se debe en buena
   parte a la calibración de sus intervalos y no a una mejor detección a igual
   costo.
3. Para Chronos-2 se rechaza en todas las variantes. Un modelo fundacional que
   pronostica muy bien no es, por eso, un buen detector de derivas por residuos.
4. Una regla estadística simple con ventana larga compite con todos los
   modelos, lo que concuerda con los trabajos en que ARIMA o modelos simples
   igualaron a modelos complejos (Abdallah et al., 2022; Calisir, 2026).
5. Las conclusiones dependen del nivel de ruido del simulador (X2): con el doble
   de ruido, la ventaja de TFT desaparece.
