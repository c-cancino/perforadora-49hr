#!/bin/bash
# X2 de la corrida final en paralelo (cada proceso salta los conjuntos que ya existen).
cd "$(dirname "$0")"
L(){ (CORRIDA=final PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 X2_MODELOS=$1 PARTE=$2 nohup ../.venv/bin/python x_exploratorios.py x2 > ../logs/final_x2_$3.log 2>&1 &); }
L arima,deepar,reglas 0/1 ard
for k in 0 1 2 3 4; do L tft $k/5 tft$k; L chronos2 $k/5 c2$k; done
