#!/bin/bash
cd "$(dirname "$0")"
WORK_ML="${MALARIA_SSA_WORK:-../work}/ml"; mkdir -p "$WORK_ML/results/suite" "$WORK_ML/results/tuning"
cd "$WORK_ML"; SRC="$OLDPWD"
while ! grep -q ALLDONE results/tuning/log.txt; do sleep 20; done
python3 -W ignore "$SRC"/suite_summary.py suite_tuned 200 > results/suite_final_log.txt 2>&1
BEST=$(python3 -c "import pandas as pd; m=pd.read_csv('results/suite_final/metrics_suite.csv').query('design==\"temporal\" and model!=\"stack\"'); print(m.sort_values('auc').model.iat[-1])")
python3 -W ignore "$SRC"/overfit_check.py gap > results/overfit_log.txt 2>&1
python3 -W ignore "$SRC"/overfit_check.py lc --best $BEST >> results/overfit_log.txt 2>&1
python3 -W ignore "$SRC"/overfit_check.py boost >> results/overfit_log.txt 2>&1
echo ALLDONE >> results/overfit_log.txt
