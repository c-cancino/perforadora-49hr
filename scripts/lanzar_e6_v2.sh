#!/bin/bash
# Corrida 2: espera la búsqueda de cada modelo y lanza E6 en 5 partes paralelas.
cd "$(dirname "$0")"
for m in tft deepar chronos2; do
  for k in 0 1 2 3 4; do
    (CORRIDA=v2 PARTE=$k/5 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 nohup bash -c "until [ -f ../resultados/corrida_v2/e5_busqueda/$m.json ]; do sleep 30; done; ../.venv/bin/python e6_ejecutar.py $m" > ../logs/v2_e6_${m}_p$k.log 2>&1 &)
  done
done
