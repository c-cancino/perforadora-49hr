# Ficha de parámetros del simulador (etapa E2)

Cada valor del archivo `configs/simulador.yaml`, con su fuente o con la
indicación de que es un **supuesto del grupo**. El simulador quedó congelado en
la etiqueta de Git `simulador-v1.0` después de aprobar la verificación E3
(`resultados/verificacion/lista_verificacion.json`), antes de entrenar
cualquier modelo. Ningún parámetro se modificó después de ver resultados.

## Operación

| Parámetro | Valor | Fuente o justificación |
|---|---|---|
| Días simulados | 365 (12 meses) | Alcance del estudio (sección 1.5) |
| Arranques por día | Entero al azar entre 4 y 8 | Supuesto del grupo (sección 4.1.2): no hay registros de una 49HR. Da ≈2200 arranques por conjunto (verificado: 2151–2251) |
| Horas de operación tras cada arranque | Uniforme entre 1,5 y 3,5 h | Supuesto del grupo; da ≈5400 h de operación al año |
| Análisis de laboratorio | Cada 125 h de operación; cada arranque recibe el último | Chambi et al. (2025) |
| Partición | Meses 1–8 / 9–10 / 11–12 | Sección 4.1.2 |

## Comportamiento normal

Todas las variables con ruido usan un proceso autorregresivo AR(1) (φ, σ de la
innovación), para que los arranques consecutivos estén correlacionados como en
una serie de tiempo real. La “desviación estándar marginal” es σ/√(1−φ²).

| Variable | Modelo sano | Fuente o justificación |
|---|---|---|
| Voltaje en barras (V) | 4160 + AR(1)(0,7; 25) | Tensión de media tensión típica de motores de perforadoras eléctricas; supuesto del grupo (≈±1 %) |
| Temperatura de la sala (°C) | 24 + 6·cos(2π·día/365) + AR(1)(0,8; 1,0) | Estacionalidad anual (verano al inicio del año, hemisferio sur); supuesto del grupo |
| Corriente de arranque (A) | 2400·V/4160 + AR(1)(0,5; 40) | Corriente de arranque ≈6 veces la nominal y proporcional a la tensión (sección 3.1.1); nivel supuesto |
| Temperatura de devanados (°C) | 45 + 0,9·T_sala + AR(1)(0,6; 1,5) | Dependencia de la temperatura ambiente (sección 3.1.1); niveles supuestos |
| Temperatura del aceite (°C) | 48 + 0,4·T_sala + AR(1)(0,7; 1,0) | Supuesto del grupo |
| Presión del aceite (kPa) | 310 − 0,5·(T_aceite − 57,6) + AR(1)(0,6; 6) | La presión baja al calentarse el aceite (menor viscosidad); niveles supuestos |
| Velocidad RMS en apoyos del motor (mm/s) | 1,8·exp(AR(1)(0,5; 0,08)) | ISO 20816-3: valores sanos en zonas A/B (verificado: p5 = 1,54; p95 = 2,09 mm/s) |
| Aceleración RMS en la caja reductora (g) | 0,45·exp(AR(1)(0,5; 0,10)) | Randall (2011): diagnóstico por aceleración; nivel supuesto |
| Hierro en aceite (ppm) | 18 + N(0; 2) por análisis | Wakiru et al. (2019); nivel supuesto |
| Viscosidad a 40 °C (cSt) | 220·(1 + N(0; 0,015)) por análisis | Aceite ISO VG 220, típico de cajas reductoras; supuesto del grupo |

## Fallas incipientes

| Parámetro | Valor | Fuente o justificación |
|---|---|---|
| Fallas por conjunto | 8: 0 en entrenamiento, 2 en validación, 6 en prueba | Sección 4.1.2 |
| Tipos de prueba | 15 de cada tipo al sumar los 10 conjuntos | Sección 4.1.2 (verificado) |
| Duración de la deriva D | Entero al azar entre 5 y 30 arranques | Sección 4.1.2 |
| Forma de la deriva | Desviación = magnitud·(k/D)², k = 1..D; magnitud completa en el arranque de la falla | **Supuesto del grupo** (decisión pendiente en el informe, resuelta en E2): crecimiento progresivo y acelerado, no un salto aislado |
| Separación mínima entre fallas | 50 arranques | Evita que dos episodios se superpongan (deriva máxima 30 + 20) |
| Margen al inicio de cada tramo | 35 arranques | La deriva y la ventana H = 20 quedan dentro del tramo de su falla |
| Después de la falla | El equipo vuelve al estado sano | Sección 4.1.2 (reparación) |

### Firmas (magnitud final, en desviaciones estándar marginales de la variable sana)

| Tipo | Variables monitoreadas | Covariables | Fuente |
|---|---|---|---|
| F1. Eléctrica y térmica | Corriente +4σ; temperatura de devanados +4σ | — | Sección 3.1.1 |
| F2. Mecánica en el motor | Velocidad RMS +5σ (en escala logarítmica; llega a ≈2,9 mm/s, límite de la zona C de ISO 20816-3) | — | ISO 20816-3; Battulga et al. (2025) |
| F3. Rodamiento o engranaje | Aceleración RMS +5σ (escala logarítmica) | Hierro +15 ppm con 5 arranques de retardo | Randall (2011); Wakiru et al. (2019) |
| F4. Lubricación | Temperatura del aceite +4σ; presión −4σ (más el efecto de la temperatura) | Viscosidad −8 % | Wakiru et al. (2019) |

Las magnitudes son **supuestos del grupo** (decisión pendiente en el informe,
resuelta en E2 y verificada en E3): se eligieron para que la desviación final
sea claramente distinguible del ruido (más de 2σ) sin ser trivial al inicio de
la deriva. El análisis de sensibilidad repite la evaluación con la mitad de la
magnitud.

## Escenarios de sensibilidad

| Escenario | Cambio respecto del base |
|---|---|
| `deriva_mitad` | Todas las firmas con la mitad de la magnitud |
| `ruido_doble` | Desviación de todas las innovaciones y del ruido de laboratorio ×2 |

Se generan con las mismas semillas: las posiciones, tipos y duraciones de las
fallas, los arranques por día y las horas de operación son idénticos al base
(verificado en E3). Se reutilizan los modelos ajustados en el escenario base,
con la normalización del base.

## Semillas

- Conjunto r: semilla de simulación `2026 + r` (r = 1..10).
- Reparto de tipos de prueba: semilla `49`.
- Entrenamiento de los modelos en el conjunto r: semilla `1000 + r`.
- Sorteo de configuraciones de hiperparámetros: semilla `7` (más un desplazamiento fijo por modelo).
