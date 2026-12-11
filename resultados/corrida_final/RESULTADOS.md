# Resultados de la corrida final (principales)

**Regla de elección** (`configs/corrida_final/regla.yaml`, fijada en el commit
7bccea3 antes de conocer los resultados de prueba de la corrida 2): para cada
modelo se usa la configuración con menor CRPS de validación entre las 32
evaluadas (8 de la corrida 1 y 24 de la corrida 2). Se arma con
`scripts/e8_corrida_final.py` y se analiza con `CORRIDA=final scripts/e7_analizar.py`.

| Modelo | Corrida de origen | CRPS validación |
|---|---|---|
| ARIMA | 1 | — |
| DeepAR | 1 | 0,4152 |
| TFT | 2 | 0,3819 |
| Chronos-2 | 2 | 0,3889 |
| Reglas | 1 | — |

## Detección (escenario base, H = 10; 60 fallas de prueba)

| Modelo | TFN [IC 95 %] | Falsas alarmas/mes [IC 95 %] | Precisión | F1 | Anticipación (arranques) |
|---|---|---|---|---|---|
| ARIMA | 0,383 [0,267; 0,500] | 1,90 [1,55; 2,25] | 0,66 | 0,62 | 3,7 |
| DeepAR | 0,167 [0,083; 0,250] | 10,80 [8,05; 13,65] | 0,47 | 0,59 | 5,3 |
| TFT | 0,100 [0,017; 0,183] | 3,60 [3,05; 4,20] | 0,72 | 0,79 | 4,5 |
| Chronos-2 | 0,700 [0,633; 0,767] | 0,30 [0,10; 0,50] | 0,83 | 0,43 | 5,3 |
| Reglas | 0,117 [0,050; 0,183] | 3,15 [2,05; 4,45] | 0,77 | 0,82 | 4,9 |

## Contraste de la hipótesis (McNemar exacta, corrección de Holm)

| Modelo | Solo el modelo | Solo ARIMA | Diferencia de TFN [IC 95 %] | p Holm | ¿Apoya H1? |
|---|---|---|---|---|---|
| DeepAR | 14 | 1 | −21,7 pp [−36,7; −6,7] | 0,001 | Sí |
| TFT | 17 | 0 | −28,3 pp [−40,0; −18,3] | < 0,001 | Sí (supera 25 pp) |
| Chronos-2 | 0 | 19 | +31,7 pp [+20,0; +45,0] | < 0,001 | No |

## Sensibilidad (TFN; entre paréntesis, falsas alarmas/mes)

| Modelo | Base | Deriva a la mitad | Ruido doble | Ruido doble, reentrenado (X2) |
|---|---|---|---|---|
| ARIMA | 0,383 (1,9) | 0,733 (0,6) | 0,033 (45,1) | 0,667 (1,1) |
| DeepAR | 0,167 (10,8) | 0,417 (8,7) | 0,000 (64,3) | 0,300 (13,5) |
| TFT | 0,100 (3,6) | 0,533 (2,0) | 0,000 (68,3) | 0,583 (1,6) |
| Chronos-2 | 0,700 (0,3) | 0,800 (0,3) | 0,767 (0,5) | 0,733 (0,5) |
| Reglas | 0,117 (3,2) | 0,500 (3,7) | 0,467 (3,6) | 0,467 (3,6) |

## Análisis exploratorios (no confirmatorios)

- **X1:** Chronos-2 sin ajuste fino deja pasar el 68,3 % de las fallas con
  contexto 512 (96,7 % con contexto 30): el ajuste no explica su resultado.
- **X2:** reentrenados con ruido doble, las falsas alarmas vuelven a niveles
  base, pero la ventaja de TFT sobre ARIMA baja de 28 a 8 puntos.
- **X3:** con la regla más estricta (98 %, persistencia 3) TFT deja pasar el
  26,7 % frente al 71,7 % de ARIMA; la ventaja no depende de la regla.

Tablas en `tablas/`, figuras en `figuras/` y exploratorios en `exploratorio/`.
Los resultados valen solo respecto del simulador.
