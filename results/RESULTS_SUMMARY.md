# Paper 1 — interim ML results (26 Nov 2026)

Sample: children aged 6–59 months tested by malaria RDT. n = 382,482 from 76 DHS/MIS surveys in 26 countries, 2006–2024. Weighted RDT positivity is 24.3%.
Analysis file: `analysis_children_6_59m.parquet`.

## Aim 1 — prediction (`metrics.csv`, `loco_by_country.csv`)
| Validation | Model | AUC | PR-AUC | Brier |
|---|---|---|---|---|
| Cluster-grouped 5-fold CV | Logistic (L2) | 0.831 | 0.570 | 0.137 |
| Cluster-grouped 5-fold CV | LightGBM | 0.860 | 0.637 | 0.126 |
| Leave-one-country-out | LightGBM | 0.805 | 0.524 | 0.145 |
| Temporal (train ≤2017, test 2018–24) | Logistic | 0.746 | 0.414 | 0.158 |
| Temporal (train ≤2017, test 2018–24) | LightGBM | 0.784 | 0.454 | 0.146 |

Top SHAP drivers (`shap_importance.csv`, `fig_shap_summary.png`):
1. Prior transmission (PfPR, 5 years before the survey)
2. Country
3. Altitude
4. Child age
5. Wealth
6. Aridity
7. Night-time lights
8. Rainfall
9. Mother's education

IRS is protective in the SHAP pattern. Individual ITN use contributes little to *prediction*.

## Aim 2 — doubly robust (AIPW / DML) effects (`causal_aipw_effects.csv`, `fig_causal_forest.png`)
- **Method:** cross-fitted AIPW with LightGBM nuisance models and 5 cluster-grouped folds.
- **Weights and propensity:** survey-weighted, with the propensity score trimmed to [0.02, 0.98].
- **Standard errors:** cluster-robust.
- **Adjustment set:**
  - child, household and maternal factors
  - season (interview month), altitude
  - country, survey type, survey year
  - transmission intensity: PfPR 2000 and the 5-year lag
  - climate and environment
  - the co-intervention (IRS, or ITN ownership for the IRS analysis)

| Exposure | Treated | Risk treated vs untreated | Risk difference (pp) | RR (95% CI) |
|---|---|---|---|---|
| Child slept under ITN | 52.8% | 23.6% vs 25.1% | −1.49 (−1.86, −1.12) | 0.94 (0.93–0.96) |
| Household owns ≥1 ITN | 73.6% | 23.8% vs 25.4% | −1.58 (−2.12, −1.04) | 0.94 (0.92–0.96) |
| IRS in last 12 m (IRS-deployed regions, n = 57,538) | 35.5% | — | −1.81 (−6.24, 2.62) | 0.92 (0.75–1.13) |

- The crude ITN-use difference is only −0.16 pp. Adjusting for confounding by transmission intensity reveals the protective effect.
- The ITN-use effect is consistent across subgroups. It is largest in absolute terms where transmission is medium or high, in infants aged 6–23 months, in rural areas and in the poorer quintiles. It is null in the richest quintile.
- **IRS caveats:**
  - IRS is targeted at whole areas. Across all surveys, 58% of children fell outside the propensity overlap, so the IRS analysis is restricted to the 128 survey-regions with ≥10% coverage.
  - Even there, the household-level estimate is imprecise.
  - IRS is better evaluated at cluster or district level (spatial analysis).

## Still to do
- **Sensitivity analyses:**
  - survey-year PfPR in LightGBM
  - E-values for unmeasured confounding
  - ITN use restricted to ITN-owning households (the effect of use given access)
  - cluster-level ITN coverage (community effect)
- **Heterogeneity:** country-level CATE map; calibration plots.
- **Paper 2:** IPTp and maternal anaemia (women's file).
