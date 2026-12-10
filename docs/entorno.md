# Entorno de ejecución (etapa E1)

Todos los modelos se ejecutaron en el mismo computador y el mismo entorno, para
que los tiempos de cómputo sean comparables (sección 4.1.2 del informe).

| Elemento | Valor |
|---|---|
| Computador | PC del laboratorio de Informática UTEM (24 núcleos, 125 GB de RAM) |
| GPU | NVIDIA GeForce RTX 4090, 24 GB |
| Controlador NVIDIA | 580.196.07 |
| CUDA (PyTorch) | 13.2 |
| Sistema operativo | Ubuntu (Linux x86_64) |
| Python | 3.11.18 (entorno aislado en `.venv/`) |
| Bibliotecas | ver `requirements.txt` |

Cada archivo de `resultados/corridas/` registra además la versión de Python, de
PyTorch, de CUDA, la GPU y el *commit* con que se ejecutó.

## Instalación

```bash
python3.11 -m venv .venv          # o: conda create -p .venv python=3.11
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests  # pruebas del simulador y del instrumento de evaluación
```

El punto de control `amazon/chronos-2` se descarga automáticamente desde
Hugging Face la primera vez que se usa.
