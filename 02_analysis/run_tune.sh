#!/bin/bash
cd "$(dirname "$0")"
WORK_ML="${MALARIA_SSA_WORK:-../work}/ml"; mkdir -p "$WORK_ML/results/suite" "$WORK_ML/results/tuning"
cd "$WORK_ML"; SRC="$OLDPWD"

for m in lightgbm xgboost catboost logistic elasticnet rf mlp; do
  python3 -W ignore "$SRC"/tune_suite.py $m >> results/tuning/log.txt 2>&1
done
for m in logistic elasticnet lightgbm xgboost catboost rf mlp; do
  [ -f results/suite_tuned/$m.npz ] && continue
  python3 -W ignore "$SRC"/model_suite.py $m --tuned >> results/tuning/log.txt 2>&1
done
echo ALLDONE >> results/tuning/log.txt
