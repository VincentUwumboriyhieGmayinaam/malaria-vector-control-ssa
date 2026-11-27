#!/bin/bash
cd "$(dirname "$0")"
WORK_ML="${MALARIA_SSA_WORK:-../work}/ml"; mkdir -p "$WORK_ML/results/suite" "$WORK_ML/results/tuning"
cd "$WORK_ML"; SRC="$OLDPWD"
for m in logistic elasticnet lightgbm xgboost catboost rf mlp; do
  [ -f results/suite/$m.npz ] && continue
  python3 -W ignore "$SRC"/model_suite.py $m >> results/suite/log.txt 2>&1
done
echo ALLDONE >> results/suite/log.txt
