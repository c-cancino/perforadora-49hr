# Registro de supuestos del simulador (objetivo 5)

Cada supuesto queda con su fuente o marcado como **supuesto del grupo**, junto
con la forma en que podría no cumplirse en una faena y a qué modelos afectaría.
Se usa en la discusión de la validez de los resultados con datos sintéticos
(sección 4.3.2 del informe).

| # | Supuesto | Fuente | Cómo podría no cumplirse en la operación real | Efecto esperado en la comparación |
|---|---|---|---|---|
| S1 | 4 a 8 arranques por día, ≈2200 al año | Supuesto del grupo | La frecuencia real depende del plan de perforación y puede variar mucho entre turnos | Con menos arranques hay menos historia de contexto; afecta más a los modelos entrenados desde cero (DeepAR, TFT) que a Chronos-2 (preentrenado) |
| S2 | Comportamiento sano estacionario (AR(1) alrededor de un nivel fijo, más la estacionalidad de la sala) | Supuesto del grupo | En una faena hay envejecimiento lento, cambios de operador, de roca y de carga | Una deriva lenta sana podría generar falsas alarmas en todos los modelos; ARIMA con d = 1 se adapta a cambios de nivel |
| S3 | Dependencias lineales: corriente ∝ voltaje; temperaturas ∝ temperatura de la sala | Sección 3.1.1 | Las relaciones reales pueden ser no lineales y con retardos | Los modelos multivariados aprovechan estas dependencias; si son más débiles, su ventaja teórica disminuye |
| S4 | Ruido gaussiano en escala lineal o logarítmica | Supuesto del grupo | Ruido real con valores atípicos, saturación de sensores y datos faltantes | Intervalos gaussianos (ARIMA, reglas) quedarían mal calibrados con colas pesadas; DeepAR usa una distribución t de Student |
| S5 | Deriva progresiva de forma cuadrática, de 5 a 30 arranques | Supuesto del grupo | Fallas reales pueden ser abruptas (sin deriva) o mucho más lentas (semanas) | Fallas abruptas no son detectables con anticipación por ningún modelo; derivas lentas favorecen alertas tempranas (que aquí cuentan como falsas alarmas) |
| S6 | Magnitud final de 4 a 5 desviaciones estándar | Supuesto del grupo, calibrado con ISO 20816-3 para F2 | Deterioros reales pueden ser más sutiles | Se evalúa con el escenario `deriva_mitad` |
| S7 | Nivel de ruido base | Supuesto del grupo | Sensores industriales pueden tener más ruido | Se evalúa con el escenario `ruido_doble` |
| S8 | Cuatro tipos de falla con firmas fijas en variables conocidas | Tabla de tipos de falla (Chambi, Wakiru, Randall, ISO 20816-3) | Fallas reales combinan mecanismos y pueden afectar variables no monitoreadas | Firmas multivariables (F1, F3, F4) favorecen por construcción a los modelos multivariados; por eso se incluyó F2 (una sola variable) |
| S9 | Ocho fallas por año, seis en los dos meses de prueba | Sección 4.1.2 | La frecuencia real de fallas es desconocida y probablemente menor | La precisión y el F1 dependen de esta frecuencia y solo se interpretan de forma comparativa |
| S10 | Entrenamiento sin fallas | Sección 4.1.2 | La historia real contiene fallas pasadas que habría que identificar | Favorece por igual a todos los modelos |
| S11 | El equipo vuelve exactamente al estado sano después de cada falla | Sección 4.1.2 | Una reparación puede cambiar el nivel nominal (por ejemplo, un rodamiento nuevo vibra distinto) | Más falsas alarmas después de las fallas |
| S12 | Laboratorio cada 125 h, sin retraso de resultados | Chambi et al. (2025) | Los resultados de laboratorio llegan días después de la muestra | Las covariables de lubricación serían aún menos informativas |
