"""Assemble all report content (narrative, APA tables, figure captions) into report_content.json for docx-js."""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import numpy as np
import pandas as pd

BASE = ML
desc = pd.read_pickle(f"{BASE}/results/desc.pkl")
ext = pd.read_pickle(f"{BASE}/results/extra.pkl")
met = pd.read_csv(f"{BASE}/results/metrics.csv")
loco = pd.read_csv(f"{BASE}/results/loco_by_country.csv")
cz = pd.read_csv(f"{BASE}/results/causal_aipw_effects.csv")
ov = pd.read_csv(f"{BASE}/results/causal_overlap_diagnostics.csv")
shap_imp = pd.read_csv(f"{BASE}/results/shap_importance.csv")
O = desc["out"]["overall"]


# ---------- Lancet number conventions ----------
def f(x, k=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:.{k}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "−").replace(".", "·")


def n(x):
    x = int(round(x))
    s = f"{x:,}"
    return s.replace(",", " ") if x >= 10000 else s.replace(",", "")


def p(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if isinstance(x, str):
        x = x.strip()
        if x in ("", "—"):
            return "—"
        if x.startswith("<"):
            return "<0·0001"
        x = float(x)
    if x < 0.0001:
        return "<0·0001"
    if x < 0.001:
        return f(x, 4)
    return f(x, 3) if x < 0.1 else f(x, 2)


def _sep(lo, hi):
    return " to " if (lo is not None and lo == lo and lo < 0) else "–"

def ci(est, lo, hi, k=2):
    return f"{f(est, k)} ({f(lo, k)}{_sep(lo, hi)}{f(hi, k)})"


def cit(est, lo, hi, k=2):
    return f"{f(est, k)} [95% CI {f(lo, k)}{_sep(lo, hi)}{f(hi, k)}]"


doc = {"blocks": [], "appendix": []}
B = doc["blocks"]


def H(text, level=1, target=None):
    (target if target is not None else B).append({"type": "heading", "text": text, "level": level})


def P(*runs, target=None, style=None):
    rr = []
    for r in runs:
        rr.append({"text": r} if isinstance(r, str) else r)
    (target if target is not None else B).append({"type": "para", "runs": rr, "style": style})


def I(t):
    return {"text": t, "italics": True}


def Bd(t):
    return {"text": t, "bold": True}


def T(num, title, header, rows, widths, note, target=None, landscape=False, group_rows=(), header2=None):
    (target if target is not None else B).append({"type": "table", "num": num, "title": title, "header": header, "header2": header2, "rows": rows,
                          "widths": widths, "note": note, "landscape": landscape, "group_rows": list(group_rows)})


def FIG(num, path, title, caption, width_in=6.5, target=None):
    (target if target is not None else B).append({"type": "figure", "num": num, "path": path, "title": title, "caption": caption, "width_in": width_in})


# ======================================================================
t4, ptab, t4c, t5, t3 = desc["t4"], desc["ptab"], desc["t4c"], desc["t5"], desc["t3"]
t1 = desc["t1"]
surv = ext["surv"]
reg, rm = ext["reg"], ext["reg_meta"]
itx = desc["itx"]
dec = desc["fig_dec"]; age = desc["fig_age"]; per = desc["fig_period"]
cov = t3.set_index(["group", "level"])
COLS = ["Household owns ≥1 ITN", "Household ITN access (mean %)", "Child slept under ITN", "Child slept under any net", "Dwelling sprayed (IRS), last 12 m"]
def prevof(var, lev):
    r = t4[(t4["variable"] == var) & (t4["level"] == lev)]
    return float(r["prev"].iat[0])
over_use = cov.loc[("Overall", "All")]
first, lastp = cov.loc[("Period", "2006-10")], cov.loc[("Period", "2020-24")]
peak = cov.loc[("Period", "2016-19")]
use_given_own = desc["use_given_own"]
cz_over = cz[cz["subgroup"] == "overall"].set_index("treatment")
itn_o, own_o, irs_o = cz_over.loc["Child slept under ITN"], cz_over.loc["Household owns >=1 ITN"], cz_over.loc["Dwelling sprayed (IRS) in last 12 m"]
ovi = ov.set_index("treatment")
def regrow(v, l=None):
    r = reg[(reg["var"] == v) & ((reg["level"] == l) if l is not None else reg["level"].isna())].iloc[0]
    return r
mt = met[met["feature_set"] == "main"].set_index(["validation", "model"])
import os, pickle as _pk
SUITE = os.environ.get("SUITE", "suite_final")
ms = pd.read_csv(f"{BASE}/results/{SUITE}/metrics_suite.csv")
msc = ms[ms.design == "cv"].set_index("model"); mst = ms[ms.design == "temporal"].set_index("model")
LBL = _pk.load(open(f"{BASE}/results/{SUITE}/confusion_suite.pkl", "rb"))["label"]
SW = _pk.load(open(f"{BASE}/results/{SUITE}/confusion_suite.pkl", "rb"))["stack_weights"]
bc_, bt_ = msc["auc"].idxmax(), mst["auc"].idxmax()
single = [m for m in msc.index if m != "stack"]
bcs, bts = msc.loc[single, "auc"].idxmax(), mst.loc[single, "auc"].idxmax()
tun = json.load(open(f"{BASE}/results/tuning/best_params.json"))
gap = pd.read_csv(f"{BASE}/results/overfit/gap.csv") if os.path.exists(f"{BASE}/results/overfit/gap.csv") else None
lcv = pd.read_csv(f"{BASE}/results/overfit/learning_curve.csv") if os.path.exists(f"{BASE}/results/overfit/learning_curve.csv") else None
bcv = pd.read_csv(f"{BASE}/results/overfit/boost_curve.csv") if os.path.exists(f"{BASE}/results/overfit/boost_curve.csv") else None
L = lambda m: LBL[m].replace(" (stacked)", "")
_TL = {"logistic": "logistic regression", "elasticnet": "elastic-net regression", "rf": "the random forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
       "catboost": "CatBoost", "mlp": "the neural network", "stack": "the super learner"}
TL = lambda m: _TL[m]
TLC = lambda m: _TL[m][0].upper() + _TL[m][1:]
lg = mt.loc[("cluster_5fold", "lightgbm")]; lr = mt.loc[("cluster_5fold", "logistic")]
lc = mt.loc[("leave_one_country_out", "lightgbm")]
tl, tll = mt.loc[("temporal_train<=2017_test>=2018", "lightgbm")], mt.loc[("temporal_train<=2017_test>=2018", "logistic")]
dom = {"Transmission and climate": 35.4, "Place": 29.9, "Household": 14.2, "Child": 6.7, "Maternal": 5.7, "Survey": 4.3, "Vector": 3.7}

# ---------------------------- Title -----------------------------------
doc["title"] = "Malaria preventive interventions and Plasmodium falciparum infection among children aged 6–59 months in 26 sub-Saharan African countries, 2006–2024: a pooled analysis of 76 Demographic and Health and Malaria Indicator Surveys using machine learning"
doc["subtitle"] = "Results section, tables, figures and supplementary appendix (draft for co-author review)"
doc["meta"] = "Dr. Klu's Project · Paper 1 · prepared 26 November 2026"

H("Note on analysis and reporting conventions", 2)
P("Estimates are weighted with DHS sampling weights rescaled to each survey's sample size. 95% CIs and p values account for clustering of children within the survey primary sampling unit. "
  "Associations between vector control and RDT positivity are reported as adjusted associations. Doubly robust (augmented inverse-probability-weighted) machine-learning estimates are presented as covariate-adjusted risk differences and risk ratios. ",
  "Because the data are cross-sectional, these quantities describe associations and are not interpreted causally. ",
  "Numbers follow Lancet conventions (mid-line decimal point; thin space as thousands separator). Tables and figures follow APA structure (numbered, titled, notes beneath).")

# ---------------------------- RESULTS ---------------------------------
H("Results", 1)
H("Study population", 2)
P(f"The pooled sample comprised {n(O['n'])} children aged 6–59 months tested for malaria by rapid diagnostic test (RDT) in {O['surveys']} surveys from {O['countries']} countries "
  f"conducted between {O['year_min']} and {O['year_max']}. These children lived in {n(O['clusters'])} survey clusters. "
  f"Malaria Indicator Surveys contributed {n(O['n_mis'])} children ({f(100 * O['n_mis'] / O['n'])}%) and standard DHS {n(O['n_dhs'])} ({f(100 * O['n_dhs'] / O['n'])}%); the remainder came from AIS and special surveys "
  f"(appendix table S1). The number of surveys per country ranged from one (Gabon, Mauritania, Niger and Sierra Leone) to seven (Senegal). "
  "Twelve of the 38 countries with household-member recodes never tested children for malaria in a DHS or MIS survey and are not included (appendix p 1).")
P(f"Overall, {f(O['prev'])}% (95% CI {f(O['lo'])}–{f(O['hi'])}) of children were RDT positive. Positivity varied more than 50-fold between countries: "
  f"from {f(t1['prev'].min())}% in {t1.loc[t1['prev'].idxmin(), 'country']} to {f(t1['prev'].max())}% in {t1.loc[t1['prev'].idxmax(), 'country']} (appendix table S1). "
  "Positivity was concentrated in the west African forest–savanna belt, the Congo basin, and the Great Lakes region, with low positivity in the Sahel margins, the east African highlands, and the southern fringe of transmission (figure 1).")
P(f"Child, household and maternal characteristics are summarised in table 1. RDT positivity rose steadily with age, from {f(prevof('Child age (months)', '6–11'))}% at 6–11 months to "
  f"{f(prevof('Child age (months)', '48–59'))}% at 48–59 months. It fell steeply across the wealth gradient, from {f(prevof('Wealth quintile', 'Poorest'))}% in the poorest to "
  f"{f(prevof('Wealth quintile', 'Richest'))}% in the richest quintile (figure 3). Positivity was {f(prevof('Residence', 'Rural'))}% among rural and {f(prevof('Residence', 'Urban'))}% among urban children. "
  f"It was {f(prevof(chr(77)+'other' + chr(39) + 's education', 'None'))}% where the mother had no schooling and {f(prevof(chr(77)+'other' + chr(39) + 's education', 'Higher'))}% where she had higher education. "
  "Unimproved water and sanitation, solid cooking fuel, no electricity, and rudimentary floors and roofs were each more common among RDT-positive children (all p<0·0001).")

H("Transmission intensity and environment", 2)
r0 = t5.set_index("variable")
pf0 = r0.loc["PfPR₂₋₁₀ in 2000 (%)"]
P(f"Children who were RDT positive lived in areas with higher historical transmission than RDT-negative children (table 2). In 2000, the mean modelled Plasmodium falciparum parasite rate (PfPR₂₋₁₀) in their clusters was "
  f"{f(pf0['mean_pos'])}% ({f(pf0['sd_pos'])}) versus {f(pf0['mean_neg'])}% ({f(pf0['sd_neg'])}). RDT positivity increased monotonically across deciles of baseline PfPR₂₋₁₀, "
  f"from {f(dec['prev'].iat[0])}% in the lowest decile (median PfPR₂₋₁₀ {f(dec['pfpr_mid'].iat[0])}%) to {f(dec['prev'].iat[-1])}% in the highest (median {f(dec['pfpr_mid'].iat[-1])}%; figure 3A). "
  "At every level, observed positivity lay below the 2000 parasite rate, consistent with the reductions in transmission since 2000. "
  f"RDT-positive children also lived at lower altitude ({f(r0.loc['Altitude (m)', 'mean_pos'], 0)} m vs {f(r0.loc['Altitude (m)', 'mean_neg'], 0)} m). Their clusters were less urbanised: night-time light radiance "
  f"was {f(r0.loc['Night-time lights (radiance)', 'mean_pos'], 2)} vs {f(r0.loc['Night-time lights (radiance)', 'mean_neg'], 2)}, and population density {n(r0.loc['Population density (per km²)', 'mean_pos'])} vs "
  f"{n(r0.loc['Population density (per km²)', 'mean_neg'])} people per km². They also had slightly higher rainfall and vegetation cover. "
  "Travel time to the nearest urban centre did not differ meaningfully by RDT status (p=0·16).")

H("Coverage of vector control over time", 2)
P(f"Across the pooled sample, {f(over_use[COLS[0]])}% of children lived in a household owning at least one insecticide-treated net (ITN) and {f(over_use[COLS[2]])}% had slept under an ITN the previous night. "
  f"Among children in ITN-owning households, {f(use_given_own)}% had slept under one. Indoor residual spraying (IRS) in the previous 12 months was reported for {f(over_use[COLS[4]])}% of children in surveys that asked about it (table 3). "
  f"ITN ownership rose from {f(first[COLS[0]])}% in 2006–10 to {f(peak[COLS[0]])}% in 2016–19 and was {f(lastp[COLS[0]])}% in 2020–24. ITN use followed the same pattern ({f(first[COLS[2]])}%, {f(peak[COLS[2]])}% and {f(lastp[COLS[2]])}%; figure 4A). "
  f"Over the same periods, pooled RDT positivity was {f(per['prev'].iat[0])}%, {f(per['prev'].iat[1])}%, {f(per['prev'].iat[2])}% and {f(per['prev'].iat[3])}% (figure 4B). "
  "The pooled period estimates partly reflect which countries were surveyed in each period. Country-specific trajectories are therefore shown separately (figure 2; appendix table S2).")
P("Within countries, trajectories were heterogeneous (figure 2). Positivity fell substantially in Burkina Faso, Ghana, Liberia, Mali and Uganda as ITN use stayed high or increased. It stayed broadly stable in Angola, Madagascar and Mozambique. In Burundi, positivity rose between 2012 and 2016 as ITN use fell. "
  f"ITN coverage was highest among rural children and the middle wealth quintiles. IRS coverage was highest in the poorest quintile ({f(cov.loc[('Wealth quintile', 'Poorest'), COLS[4]])}%) and in rural areas "
  f"({f(cov.loc[('Residence', 'Rural'), COLS[4]])}%), reflecting the geographic targeting of spraying campaigns.")

H("Unadjusted and stratified associations", 2)
tert = itx.set_index(["tertile", "itn"])
P(f"In unadjusted comparisons, RDT positivity was almost identical among children who had and had not slept under an ITN ({f(prevof('Child slept under ITN', 'Yes'))}% vs {f(prevof('Child slept under ITN', 'No'))}%; p={p(ptab['Child slept under ITN'][0])}; table 1). "
  "Stratification by baseline transmission revealed a different pattern (figure 5). "
  f"In the lowest tertile of PfPR₂₋₁₀ in 2000, positivity was slightly higher among ITN users ({f(tert.loc[('Low', 'Slept under ITN'), 'prev'])}% vs {f(tert.loc[('Low', 'No ITN'), 'prev'])}%). "
  f"In the middle tertile it was lower ({f(tert.loc[('Medium', 'Slept under ITN'), 'prev'])}% vs {f(tert.loc[('Medium', 'No ITN'), 'prev'])}%), and in the highest tertile also lower ({f(tert.loc[('High', 'Slept under ITN'), 'prev'])}% vs {f(tert.loc[('High', 'No ITN'), 'prev'])}%). "
  "ITN use was more common where transmission was higher, which masks the lower positivity among ITN users within comparable transmission settings in the crude comparison.")

H("Multivariable survey-weighted regression", 2)
ri, rh, rs = regrow("itn", "Yes"), regrow("hhitn", "Yes"), regrow("irs_cat", "Yes")
rp = regrow("pfpr10")
P(f"In the multivariable survey-weighted logistic regression (n={n(rm['n'])} children with complete covariate data in {n(rm['clusters'])} clusters; table 4), sleeping under an ITN was associated with lower odds of RDT positivity "
  f"(adjusted odds ratio [aOR] {cit(ri['aor'], ri['lo'], ri['hi'])}; p={p(ri['p'])}). The model adjusted for household ITN ownership, IRS, child, household, maternal and environmental characteristics, survey year, country and interview month. "
  f"Household ITN ownership (aOR {cit(rh['aor'], rh['lo'], rh['hi'])}) and IRS in the previous 12 months (aOR {cit(rs['aor'], rs['lo'], rs['hi'])}) were also independently associated with lower odds. "
  f"Each 10-percentage-point increase in baseline PfPR₂₋₁₀ was associated with 20% higher odds (aOR {cit(rp['aor'], rp['lo'], rp['hi'])}). "
  f"The wealth gradient persisted after adjustment (richest vs poorest aOR {cit(regrow('wealth', 'Richest')['aor'], regrow('wealth', 'Richest')['lo'], regrow('wealth', 'Richest')['hi'])}), as did maternal education "
  f"(higher vs none aOR {cit(regrow('medu', 'Higher')['aor'], regrow('medu', 'Higher')['lo'], regrow('medu', 'Higher')['hi'])}) and child age (48–59 vs 6–11 months aOR {cit(regrow('age_band', '48–59')['aor'], regrow('age_band', '48–59')['lo'], regrow('age_band', '48–59')['hi'])}). "
  f"Each additional survey year was associated with 5% lower odds (aOR {cit(regrow('year_c')['aor'], regrow('year_c')['lo'], regrow('year_c')['hi'])}).")

H("Doubly robust machine-learning estimates", 2)
def czr(t, sg, lv):
    r = cz[(cz["treatment"] == t) & (cz["subgroup"] == sg) & (cz["level"].astype(str) == lv)]
    return r.iloc[0]
P(f"Doubly robust estimates combined machine-learning models for the outcome and for each intervention, with cross-fitting (table 5; figure 9). After adjustment, the predicted RDT positivity was {f(itn_o['risk_treated'])}% if all children had slept under an ITN "
  f"and {f(itn_o['risk_untreated'])}% if none had. This is an adjusted risk difference of {f(itn_o['rd_pp'], 2)} percentage points (95% CI {f(itn_o['rd_lo'], 2)} to {f(itn_o['rd_hi'], 2)}) and an adjusted risk ratio (aRR) of "
  f"{cit(itn_o['rr'], itn_o['rr_lo'], itn_o['rr_hi'])}, compared with a crude difference of {f(ovi.loc['Child slept under ITN', 'naive_rd_pp'], 2)} percentage points. "
  f"Household ITN ownership showed a similar adjusted association (aRR {cit(own_o['rr'], own_o['rr_lo'], own_o['rr_hi'])}). "
  f"For IRS, estimation was restricted to the 128 survey regions in which at least 10% of children's dwellings had been sprayed ({n(irs_o['n'])} children). In these regions, the adjusted association was in the same direction but imprecise "
  f"(aRR {cit(irs_o['rr'], irs_o['rr_lo'], irs_o['rr_hi'])}).")
a_lo, a_me, a_hi = czr("Child slept under ITN", "pfpr2000_tertile", "low"), czr("Child slept under ITN", "pfpr2000_tertile", "medium"), czr("Child slept under ITN", "pfpr2000_tertile", "high")
a_y, a_o = czr("Child slept under ITN", "age_group", "6-23 m"), czr("Child slept under ITN", "age_group", "24-59 m")
a_r, a_u = czr("Child slept under ITN", "residence", "rural"), czr("Child slept under ITN", "residence", "urban")
a_p, a_ri = czr("Child slept under ITN", "wealth_quintile", "1.0"), czr("Child slept under ITN", "wealth_quintile", "5.0")
P(f"The ITN association was consistent in direction across subgroups (figure 9). The absolute adjusted difference was larger in the medium ({f(a_me['rd_pp'], 2)} percentage points) and high ({f(a_hi['rd_pp'], 2)}) than in the low ({f(a_lo['rd_pp'], 2)}) baseline transmission tertile. "
  f"In relative terms, the association was strongest in low-transmission settings (aRR {f(a_lo['rr'], 2)} vs {f(a_hi['rr'], 2)} in high-transmission settings). "
  f"It was more pronounced in infants aged 6–23 months (aRR {cit(a_y['rr'], a_y['rr_lo'], a_y['rr_hi'])}) than in children aged 24–59 months ({cit(a_o['rr'], a_o['rr_lo'], a_o['rr_hi'])}). "
  f"It was present in rural ({f(a_r['rd_pp'], 2)} percentage points) and urban ({f(a_u['rd_pp'], 2)}) children. It was evident in the poorest quintile ({f(a_p['rd_pp'], 2)} percentage points) but not in the richest "
  f"({f(a_ri['rd_pp'], 2)}; 95% CI {f(a_ri['rd_lo'], 2)} to {f(a_ri['rd_hi'], 2)}). Estimates were stable across survey periods (appendix table S4).")
P(f"Propensity scores showed adequate overlap for ITN use and ownership; fewer than 2% of children had scores outside 0·02–0·98. Overlap was limited for IRS even within IRS-deployed regions ({f(ovi.loc['Dwelling sprayed (IRS) in last 12 m', 'pct_trimmed'])}% outside the range; appendix table S5).")

ST = pd.read_csv(f"{BASE}/results/sens_table.csv"); SC = pd.read_csv(f"{BASE}/results/sens_community.csv").set_index("run")
st = lambda ex, k: ST[(ST.exposure == ex) & (ST.analysis.str.startswith(k))].iloc[0]
H("Sensitivity analyses for the intervention estimates", 3)
_m, _mr, _mm = st("itn_use", "Main"), st("itn_use", "RDT, children also"), st("itn_use", "Microscopy")
_na, _nm, _nd = st("itn_use", "Excluding"), st("itn_use", "Adjusted without"), st("itn_use", "Negative control: diarrhoea")
P(f"The ITN-use estimate was stable across sensitivity analyses (appendix table S9; appendix figure S3). "
  f"In the {n(_mm['n'])} children tested by both RDT and microscopy, the association was slightly stronger with microscopy (aRR {cit(_mm['rr'], _mm['rr_lo'], _mm['rr_hi'])}) than with RDT ({cit(_mr['rr'], _mr['rr_lo'], _mr['rr_hi'])}), "
  f"consistent with HRP2 antigen persisting after treatment and diluting RDT-based contrasts. "
  f"Excluding children given an ACT for a recent fever ({cit(_na['rr'], _na['rr_lo'], _na['rr_hi'])}) and adjusting without any Malaria Atlas Project layer ({cit(_nm['rr'], _nm['rr_lo'], _nm['rr_hi'])}) left the estimate essentially unchanged, "
  f"so it does not depend on the modelled transmission surfaces. "
  f"ITN use was not associated with diarrhoea, an outcome nets should not affect (aRR {cit(_nd['rr'], _nd['rr_lo'], _nd['rr_hi'])}), which argues against strong residual confounding by wealth or care-seeking; "
  f"for cough the estimate was slightly above 1 (aRR {cit(st('itn_use', 'Negative control: cough')['rr'], st('itn_use', 'Negative control: cough')['rr_lo'], st('itn_use', 'Negative control: cough')['rr_hi'])}), in the opposite direction to the malaria association, "
  "which may reflect more complete symptom reporting in net-using households and would, if anything, bias the malaria association towards the null. "
  f"The E-value for the main estimate was {f(_m['e_point'], 2)} ({f(_m['e_ci'], 2)} for the confidence limit): an unmeasured confounder would need a risk ratio of about {f(_m['e_ci'], 1)} with both ITN use and RDT positivity, beyond the measured covariates, to move the confidence interval to the null. "
  f"Household ITN ownership showed the same pattern. The IRS estimate was imprecise in most analyses; with microscopy as the outcome it was aRR {cit(st('irs', 'Microscopy')['rr'], st('irs', 'Microscopy')['rr_lo'], st('irs', 'Microscopy')['rr_hi'])} "
  f"(RDT in the same children {cit(st('irs', 'RDT, children also')['rr'], st('irs', 'RDT, children also')['rr_lo'], st('irs', 'RDT, children also')['rr_hi'])}), again suggesting that RDT-based estimates are attenuated.")
_cn, _cu = SC.loc["comm_nonusers"], SC.loc["comm_users"]
P(f"Community ITN coverage of at least 50% (other children in the same cluster) was not clearly associated with RDT positivity after adjustment, either among children who did not sleep under a net "
  f"(aRR {cit(_cn['rr'], _cn['rr_lo'], _cn['rr_hi'])}) or among those who did ({cit(_cu['rr'], _cu['rr_lo'], _cu['rr_hi'])}; appendix table S10). "
  f"Unadjusted, positivity was {f(_cn['naive_rd_pp'], 1)} percentage points higher among non-users in high-coverage clusters, reflecting the targeting of nets to high-transmission areas; adjustment removed this, but these cross-sectional data could not detect a community (mass) effect.")

H("Predictive performance and predictor importance", 2)
boost = ["xgboost", "lightgbm", "catboost"]; trees = boost + ["rf"]
md = pd.read_csv(f"{BASE}/results/suite_default/metrics_suite.csv").query("design=='temporal'").set_index("model")
P(f"Seven learners and a stacked super learner were compared using the same predictors, survey weights and validation splits (table 6). "
  f"Under cluster-grouped five-fold cross-validation, AUC ranged from {f(msc['auc'].min(), 3)} ({TL(msc['auc'].idxmin())}) to {f(msc['auc'].max(), 3)} ({TL(bc_)}). "
  f"The four tree ensembles (random forest, XGBoost, LightGBM and CatBoost) performed almost identically (AUC {f(msc.loc[trees, 'auc'].min(), 3)}–{f(msc.loc[trees, 'auc'].max(), 3)}) and exceeded both regression models by about {f(msc.loc[trees, 'auc'].mean() - msc.loc[['logistic', 'elasticnet'], 'auc'].mean(), 2)}, "
  f"with the neural network in between ({f(msc.loc['mlp', 'auc'], 3)}). "
  f"The super learner, which gave most weight to XGBoost, CatBoost and the random forest, gained little over the best single learner (AUC {f(msc.loc['stack', 'auc'], 3)} vs {f(msc.loc[bcs, 'auc'], 3)}).")
P(f"On the held-out test set (surveys from 2018–24, models trained on 2006–17), discrimination was lower for every model (table 6; figure 6). "
  f"{TLC(bt_)} ranked first (AUC {cit(mst.loc[bt_, 'auc'], mst.loc[bt_, 'auc_lo'], mst.loc[bt_, 'auc_hi'], 3)}), but the three boosting learners were within "
  f"{f(mst.loc[bt_, 'auc'] - mst.loc[boost, 'auc'].min(), 3)} of it ({f(mst.loc[boost, 'auc'].min(), 3)}–{f(mst.loc[boost, 'auc'].max(), 3)}); "
  f"logistic regression reached {cit(mst.loc['logistic', 'auc'], mst.loc['logistic', 'auc_lo'], mst.loc['logistic', 'auc_hi'], 3)} and the neural network {f(mst.loc['mlp', 'auc'], 3)}. "
  f"Calibration slopes in the test set were close to 1 for the boosting learners and the super learner ({f(mst.loc[boost + ['stack'], 'cal_slope'].min(), 2)}–{f(mst.loc[boost + ['stack'], 'cal_slope'].max(), 2)}), "
  f"but well below 1 for the regression models ({f(mst.loc[['logistic', 'elasticnet'], 'cal_slope'].min(), 2)}–{f(mst.loc[['logistic', 'elasticnet'], 'cal_slope'].max(), 2)}) and the neural network ({f(mst.loc['mlp', 'cal_slope'], 2)}), whose predictions were too extreme for the later surveys; "
  f"the random forest's slope above 1 ({f(mst.loc['rf', 'cal_slope'], 2)}) indicates predictions that were too conservative.")
P(f"Hyperparameter tuning, done only in the 2006–17 training data, improved inner cross-validated log-loss most for the random forest ({f(tun['rf']['default_logloss'], 4)} to {f(tun['rf']['inner_cv_logloss'], 4)}) and neural network, "
  f"by at most {f(max((tun[m]['default_logloss'] or tun[m]['inner_cv_logloss']) - tun[m]['inner_cv_logloss'] for m in boost), 4)} for the boosting learners, and not at all for the regression models (appendix table S7). "
  f"The tuned boosting learners were more strongly regularised (smaller learning rates, more subsampling and larger penalties). Compared with their default settings, this lowered within-period cross-validated AUC slightly "
  f"but raised test-set AUC (XGBoost {f(md.loc['xgboost', 'auc'], 3)} to {f(mst.loc['xgboost', 'auc'], 3)}; LightGBM {f(md.loc['lightgbm', 'auc'], 3)} to {f(mst.loc['lightgbm', 'auc'], 3)}; CatBoost {f(md.loc['catboost', 'auc'], 3)} to {f(mst.loc['catboost', 'auc'], 3)}) "
  f"and moved calibration slopes towards 1 (LightGBM {f(md.loc['lightgbm', 'cal_slope'], 2)} to {f(mst.loc['lightgbm', 'cal_slope'], 2)}), consistent with less overfitting to the training period. "
  + ((lambda G: f"In the overfitting check (appendix table S8; appendix figure S1A), tuning reduced the training–validation AUC gap for XGBoost from {f(G.loc[('xgboost', 'default')], 3)} to {f(G.loc[('xgboost', 'tuned')], 3)} "
     f"and for LightGBM from {f(G.loc[('lightgbm', 'default')], 3)} to {f(G.loc[('lightgbm', 'tuned')], 3)} (CatBoost {f(G.loc[('catboost', 'default')], 3)} to {f(G.loc[('catboost', 'tuned')], 3)}); the regression models showed almost none ({f(G.loc[('logistic', 'tuned')], 3)}). "
     f"The tuned random forest fitted its training data most closely (gap {f(G.loc[('rf', 'tuned')], 3)}), as expected for deep bagged trees, but its validation AUC still improved ({f(gap.set_index(['model', 'version']).loc[('rf', 'default'), 'val_auc'], 3)} to {f(gap.set_index(['model', 'version']).loc[('rf', 'tuned'), 'val_auc'], 3)}). "
     f"The learning curve for {TL(lcv['model'].iat[0])} flattened as training size grew (validation AUC {f(lcv['val_auc'].iat[-2], 3)} with 75% and {f(lcv['val_auc'].iat[-1], 3)} with 100% of training clusters), "
     "and validation log-loss for the boosted models had levelled off by the number of trees selected (appendix figure S1B–C). "
     "Overfitting within the training period was therefore modest after tuning; the larger loss of performance came from change between survey periods.")(gap.assign(g=gap.train_auc - gap.val_auc).set_index(['model', 'version'])['g']) if gap is not None else ""))
P(f"At a cut-off fixed in the training data (Youden's index), {TL(bt_)} identified {f(100 * mst.loc[bt_, 'sensitivity'])}% of RDT-positive and {f(100 * mst.loc[bt_, 'specificity'])}% of RDT-negative children in the test set "
  f"(positive predictive value {f(100 * mst.loc[bt_, 'ppv'])}%, negative predictive value {f(100 * mst.loc[bt_, 'npv'])}%; figure 7). "
  f"The regression models and the neural network, whose predicted risks shifted most, identified fewer than half of RDT-positive children at their training cut-offs "
  f"(sensitivity {f(100 * mst.loc[['logistic', 'elasticnet', 'mlp'], 'sensitivity'].min())}–{f(100 * mst.loc[['logistic', 'elasticnet', 'mlp'], 'sensitivity'].max())}%). "
  f"LightGBM, whose test-set AUC was within {f(mst.loc[bt_, 'auc'] - mst.loc['lightgbm', 'auc'], 3)} of the best model, was retained for SHAP interpretation and as the learner in the doubly robust analyses because it is fast and has exact tree SHAP values. "
  f"With whole countries held out, LightGBM reached AUC {f(lc['auc'], 3)}; country-specific AUC ranged from {f(loco['auc'].min(), 2)} ({loco.loc[loco['auc'].idxmin(), 'country']}) to {f(loco['auc'].max(), 2)} ({loco.loc[loco['auc'].idxmax(), 'country']}) (appendix table S3).")
RC = pd.read_csv(f"{BASE}/results/recal.csv").set_index(["model", "version"]); DC = pd.read_csv(f"{BASE}/results/dca.csv")
nb = lambda m, t: DC[(DC.model == m) & (np.isclose(DC.t, t))]["nb"].iat[0]
NMP = pd.read_csv(f"{BASE}/results/sens/nomap_predict.csv").set_index("model") if os.path.exists(f"{BASE}/results/sens/nomap_predict.csv") else None
P(f"In decision-curve analysis on the test set, the boosting learners and super learner gave the highest net benefit across risk thresholds of 10–40% (appendix figure S2A). "
  f"At a 20% threshold, net benefit was {f(nb('stack', 0.2), 3)} for the super learner, {f(nb('logistic', 0.2), 3)} for logistic regression and {f(nb('treat_all', 0.2), 3)} for testing every child. "
  f"Updating each model's intercept and slope with data from other test-period surveys restored calibration (calibration slopes {f(RC.xs('updated', level='version')['cal_slope'].min(), 2)}–{f(RC.xs('updated', level='version')['cal_slope'].max(), 2)}); "
  f"expected calibration error fell from {f(RC.loc[('logistic', 'original'), 'ece'], 3)} to {f(RC.loc[('logistic', 'updated'), 'ece'], 3)} for logistic regression and from {f(RC.loc[('stack', 'original'), 'ece'], 3)} to {f(RC.loc[('stack', 'updated'), 'ece'], 3)} for the super learner (appendix table S11; appendix figure S2B). "
  + (f"Without the Malaria Atlas Project layers, LightGBM reached AUC {f(NMP.loc['lightgbm', 'cv_auc'], 3)} under cross-validation and {f(NMP.loc['lightgbm', 'temporal_auc'], 3)} on the test set (with them: {f(msc.loc['lightgbm', 'auc'], 3)} and {f(mst.loc['lightgbm', 'auc'], 3)}), "
     "so predictive performance did not rely on modelled transmission surfaces." if NMP is not None else ""))
P("SHAP values showed that prediction was dominated by where children lived. Recent transmission intensity (PfPR₂₋₁₀ five years before the survey), country, altitude, child age and household wealth were the five most influential predictors (figure 8A). "
  "Grouped by domain, transmission and climate accounted for 35·4% of total predictor importance, place-related characteristics for 29·9% and household socioeconomic position for 14·2%. "
  "Individual and household vector-control variables accounted for 3·7% (figure 8B). Thus vector control contributed little to predicting an individual child's RDT result once transmission setting and socioeconomic position were known, "
  "even though it was consistently associated with lower positivity in the adjusted analyses. The two measures answer different questions: SHAP importance reflects how much a variable helps to sort children by risk, "
  "which is small for an exposure that varies little within high-coverage areas and is correlated with transmission, whereas the doubly robust estimates address how risk differs with the exposure when other factors are held fixed.")
rows = []
for des, lab, src in [("cv", "Internal validation: cluster-grouped 5-fold CV, surveys 2006–24", msc), ("temporal", "Held-out test set: trained on 2006–17, tested on 2018–24", mst)]:
    r0 = src.iloc[0]
    rows.append({"cells": [f"{lab} (n={n(r0['n'])}; positivity {f(100 * r0['prevalence'])}%)", "", "", "", "", "", ""], "group": True})
    for m in src.sort_values("auc", ascending=False).index:
        r = src.loc[m]
        dl = "Reference" if r["d_auc_vs_best"] == 0 else f"{f(r['d_auc_vs_best'], 3)} ({f(r['d_lo'], 3)} to {f(r['d_hi'], 3)})"
        rows.append({"cells": [" " + LBL[m], ci(r["auc"], r["auc_lo"], r["auc_hi"], 3), dl, f(r["pr_auc"], 3), f(r["brier"], 3), f(r["cal_slope"], 2), f(r["cal_intercept"], 2)],
                     "bold": bool(r["d_auc_vs_best"] == 0)})
T(6, "Predictive Performance of Seven Machine-Learning and Regression Models and a Stacked Super Learner for Malaria RDT Positivity, by Validation Design",
  ["Model", "AUC (95% CI)", "Difference in AUC vs best (95% CI)", "PR-AUC", "Brier score", "Calibration slope", "Calibration intercept"], rows,
  [3700, 2100, 2500, 1000, 1000, 1200, 1300],
  "All metrics are survey-weighted; models are ordered by AUC within each design, and the best model is in bold. 95% CIs are from 200 cluster-bootstrap resamples. "
  "Predictors (43) were identical for every model: ITN use, household ITN ownership and access, IRS, child, household and maternal characteristics, interview month, altitude, survey year, type and country, and environmental covariates. "
  "Hyperparameters were tuned in the 2006–17 surveys only (appendix table S7). The super learner is a logistic meta-learner fitted to the out-of-fold predictions of the seven learners "
  f"(weights: {', '.join(f'{L(k)} {f(v, 2)}' for k, v in sorted(SW.items(), key=lambda kv: -kv[1]))}). "
  "Calibration slope and intercept come from a weighted logistic recalibration on the logit of predicted risk; ideal values are 1 and 0. "
  "AUC=area under the receiver operating characteristic curve. PR-AUC=area under the precision–recall curve. Brier score=mean squared error of predicted probabilities (lower is better). CV=cross-validation. MLP=multilayer perceptron.", landscape=True)

# ---------------------------- FIGURES ---------------------------------
F = f"{ML}/figs/"
FIG(1, F + "Fig1_map_cluster_prevalence.png", "Geographic Distribution of Malaria RDT Positivity Among Children Aged 6–59 Months, by Survey Cluster",
    "Each point is one survey cluster from the most recent survey with malaria testing in each of the 26 study countries (survey years 2016–2024; 10 064 clusters with at least five children tested). "
    "Colour shows the weighted proportion of children aged 6–59 months who were RDT positive, in six ordered classes. Cluster coordinates are displaced by DHS (up to 2 km urban and 5 km rural; up to 10 km for 1% of rural clusters) to protect confidentiality. "
    "Darker grey marks the 26 study countries. Lighter grey marks countries without DHS/MIS malaria testing or outside the study region. Positivity clusters in the west African forest–savanna belt, the Congo basin and the Great Lakes region, with low positivity in the Sahel margins, the Kenyan and Rwandan highlands, and southern Madagascar. "
    "Map in Africa Albers Equal-Area Conic projection (WGS84 datum) with 10° graticule, scale bar and north arrow. Boundaries: Natural Earth (public domain). RDT=rapid diagnostic test.", 6.3)
FIG(2, F + "Fig2_country_trends.png", "Trends in Malaria RDT Positivity and ITN Use Among Children Aged 6–59 Months, by Country and Survey Year",
    "Small multiples, one panel per country, ordered by RDT positivity in the most recent survey (highest first). Blue solid line with circles: weighted RDT positivity with 95% CI (shaded band and whiskers). Orange dashed line with squares: weighted proportion of children who slept under an ITN the night before the survey. "
    "Points are individual surveys (76 surveys); countries with one survey show single points. Both series share one percentage axis (0–100%). "
    "The panels show how far within-country trajectories differ: positivity fell steeply in Burkina Faso, Ghana, Mali and Uganda, while it plateaued or rose elsewhere despite high ITN use. These descriptive trends do not adjust for changes in survey season, sampling design or other interventions.", 6.5)
FIG(3, F + "Fig3_gradients.png", "Malaria RDT Positivity Among Children Aged 6–59 Months by Baseline Transmission Intensity, Child Age and Household Wealth",
    f"(A) Weighted RDT positivity across deciles of the cluster P falciparum parasite rate in 2–10-year-olds in 2000 (Malaria Atlas Project), plotted at the decile median. The grey diagonal is the line of equality; positivity lies below it at every level, consistent with declines in transmission since 2000. "
    f"(B) Positivity by child age in months, with 95% CIs. (C) Positivity by household wealth quintile. "
    f"Positivity rises about 22-fold across baseline transmission deciles, almost doubles between 6–11 and 48–59 months, and is nearly five times higher in the poorest than in the richest quintile.", 6.5)
FIG(4, F + "Fig4_coverage_period.png", "Coverage of Vector Control and Malaria RDT Positivity Among Children Aged 6–59 Months, by Survey Period",
    "(A) Weighted coverage of household ITN ownership, population ITN access, child ITN use and IRS in the past 12 months, by survey period (2006–10, 2011–15, 2016–19, 2020–24); the latest value is labelled at the right. ITN measures are blue (ownership solid, access dashed), child ITN use is orange with squares, and IRS is grey with triangles. Population ITN access and child ITN use follow nearly identical paths. "
    "(B) Weighted RDT positivity in the same periods with 95% CIs. Coverage peaked in 2016–19 and was lower in 2020–24. Positivity fell sharply after 2006–10 and changed little afterwards. "
    "Period estimates pool different sets of countries and are not adjusted for country composition; see figure 2 for within-country trends.", 6.5)
FIG(5, F + "Fig5_itn_by_transmission.png", "Malaria RDT Positivity by ITN Use, Overall and Within Tertiles of Baseline Transmission Intensity",
    "Dots show weighted RDT positivity among children aged 6–59 months who did (blue) and did not (grey) sleep under an ITN the previous night, with 95% CIs (horizontal whiskers). Labels give the difference in percentage points (users minus non-users). "
    "The top row is the unstratified comparison; the lower rows are stratified by tertile of cluster PfPR₂₋₁₀ in 2000. The near-zero crude difference conceals lower positivity among ITN users within the medium- and high-transmission strata. "
    "ITN use was more common in higher-transmission areas, so transmission setting confounds the crude comparison. Unadjusted for other covariates.", 5.6)
FIG(6, F + "Fig6_model_performance.png", "Discrimination and Calibration of Eight Models Predicting Malaria RDT Positivity in the Held-Out Test Set (Surveys 2018–24)",
    f"(A) Survey-weighted receiver operating characteristic (ROC) curves and (B) calibration (mean predicted probability against observed weighted RDT positivity within deciles of predicted risk) for models trained on surveys from 2006–17 and applied unchanged to 2018–24 surveys. "
    f"The best model ({L(bt_)}) is shown in blue, logistic regression (the conventional reference) in dashed orange, and the other six models in grey; their individual results are in figure 7 and table 6. "
    f"The grey diagonal marks chance discrimination (A) or perfect calibration (B). In later surveys all models over-predicted risk in the highest deciles (points below the diagonal); logistic regression also under-predicted risk in low-risk children, the pattern of a calibration slope below 1.", 6.5)
FIG(7, F + "Fig7_confusion_heatmap.png", "Classification Performance of Eight Models Predicting Malaria RDT Positivity in the Held-Out Test Set: Confusion Matrices and Summary Metrics",
    "(A) Survey-weighted 2×2 confusion matrices, ordered by AUC. Rows are the observed RDT result and columns the predicted class. Each cell shows the weighted percentage of the observed class (rows sum to 100%; the diagonal gives specificity and sensitivity) and the unweighted number of children; shading follows the percentage. "
    "Each model's cut-off maximised Youden's index in its out-of-fold predictions for the 2006–17 training surveys and was then applied unchanged to the 2018–24 test set, so no test data were used to choose it. "
    "(B) Survey-weighted metrics in the test set; AUC is shown with its cluster-bootstrap 95% CI. AUC, PR-AUC, Brier score and calibration slope do not depend on the cut-off; sensitivity, specificity, PPV, NPV and F1 do. "
    "Shading ranks the eight models within each metric (darkest = best; lower is better for the Brier score, and closer to 1 is better for the calibration slope), so it shows relative, not absolute, performance. "
    f"Positive predictive values were below 50% for all models because RDT positivity in the test set was {f(100 * mst['prevalence'].iat[0])}%. "
    "PPV=positive predictive value. NPV=negative predictive value. PR-AUC=area under the precision–recall curve.", 6.5)
FIG(8, F + "Fig8_shap.png", "Contribution of Predictors to Model-Predicted Malaria RDT Positivity (SHAP)",
    "(A) SHapley Additive exPlanations (SHAP) values for the 15 most influential predictors in the full LightGBM model (random sample of 2 500 children per row from 20 000). Each point is one child. Its horizontal position is the predictor's contribution to the log-odds of RDT positivity, and its colour is the predictor value (blue=low, red=high; grey=categorical). "
    "(B) Share of total mean absolute SHAP value by predictor domain; vector control is highlighted. Transmission and place accounted for about two-thirds of predictive contribution, and individual vector-control variables for 3·7%. "
    "SHAP values describe the model's predictions, not causal effects.", 6.5)
FIG(9, F + "Fig9_forest_adjusted.png", "Doubly Robust Adjusted Risk Ratios for Malaria RDT Positivity Associated With ITN Use, Household ITN Ownership and IRS, Overall and by Subgroup",
    "Adjusted risk ratios (points) and 95% CIs (lines; for ITN use and ownership the CIs are often narrower than the plotting symbol) from augmented inverse-probability-weighted estimation with LightGBM nuisance models, on a log scale; the vertical line marks no association (risk ratio 1). The blue diamond is the overall estimate. "
    "Arrows indicate confidence limits beyond the plotted range. The IRS panel is restricted to survey regions where IRS had been deployed (≥10% coverage), so its estimates are imprecise. "
    "Wealth quintiles shown: poorest, middle and richest; all quintiles and survey periods are in appendix table S4. Adjustment set as in table 5.", 6.5)

# ---------------------------- APPENDIX --------------------------------
A = doc["appendix"]
H("Supplementary appendix", 1, A)
H("Countries excluded from the malaria-outcome analysis", 2, A)
P("Thirty-eight countries had at least one DHS/MIS household-member recode. Twelve had no survey in which children were tested for malaria, so they contribute to descriptive coverage analyses only. These were Central African Republic, Chad, Comoros, Congo, Eswatini, Ethiopia, Lesotho, Namibia, São Tomé and Príncipe, South Africa, Zambia and Zimbabwe. "
  "In the DHS-7 recodes for Chad (2014), Comoros (2012), Congo (2011), Namibia (2013) and Zimbabwe (2015), the malaria test variables are present in the dictionary but empty. Sudan (1989) and Ondo State, Nigeria (1986) have no household-member recode.", target=A)
rows = [{"cells": [r["country"].replace("Congo Democratic Republic", "DR Congo"), str(r["n_surveys"]), r["years"], r["types"], n(r["n"]), n(r["n_clusters"]), f"{f(r['prev'])} ({f(r['lo'])}–{f(r['hi'])})"]} for _, r in t1.iterrows()]
rows.append({"cells": ["Total", str(O["surveys"]), "2006–24", "", n(O["n"]), n(O["clusters"]), f"{f(O['prev'])} ({f(O['lo'])}–{f(O['hi'])})"], "bold": True})
T("S1", "Surveys and Children Contributing to the Analysis, and Pooled Malaria RDT Positivity, by Country",
  ["Country", "Surveys, n", "Survey years", "Survey types", "Children, n", "Clusters, n", "RDT positivity, % (95% CI)"], rows, [2000, 900, 2400, 1300, 1000, 900, 1700],
  "Countries ordered by pooled RDT positivity. Positivity is weighted and pooled over each country's surveys. AIS=AIDS Indicator Survey. OTH=other DHS-programme survey.", target=A)
rows = []
for _, r in surv.iterrows():
    rows.append({"cells": [r["country"].replace("Congo Democratic Republic", "DR Congo"), str(r["year"]), r["type"], n(r["n"]), n(r["clusters"]),
                           f"{f(r['rdt'])} ({f(r['rdt_lo'])}–{f(r['rdt_hi'])})", f(r["own"]), f(r["access"]), f(r["use"]), f(r["irs"]) if not np.isnan(r["irs"]) else "NA", f(r["pfpr2000"]) if not np.isnan(r["pfpr2000"]) else "NA"]})
T("S2", "Malaria RDT Positivity and Coverage of Vector Control Among Children Aged 6–59 Months, by Country and Survey",
  ["Country", "Year", "Type", "Children, n", "Clusters, n", "RDT positivity, % (95% CI)", "Owns ITN, %", "ITN access, %", "Slept under ITN, %", "IRS, %", "PfPR₂₋₁₀ 2000, %"], rows,
  [1750, 650, 700, 1000, 900, 1700, 950, 950, 1000, 800, 1100],
  "One row per survey (76 surveys), ordered by country and year. All percentages are weighted. Year is the DHS reference year of the survey. IRS: NA where the survey did not ask about spraying. "
  "PfPR₂₋₁₀ 2000: mean Malaria Atlas Project parasite rate in 2000 across the survey's clusters; NA where the DHS geospatial covariate file was unavailable or coordinates were missing.", target=A, landscape=True)
rows = [{"cells": [r["country"].replace("Congo Democratic Republic", "DR Congo"), n(r["n"]), f(100 * r["prevalence"]), f(100 * r["mean_pred"]), f(r["auc"], 3), f(r["pr_auc"], 3), f(r["brier"], 3)]}
        for _, r in loco.sort_values("auc", ascending=False).iterrows()]
T("S3", "Leave-One-Country-Out Performance of the LightGBM Model, by Held-Out Country",
  ["Held-out country", "n", "Observed positivity, %", "Mean predicted, %", "AUC", "PR-AUC", "Brier score"], rows, [2400, 1000, 1200, 1200, 900, 900, 1000],
  "For each country, the model was trained on the other 25 countries (without the country predictor) and evaluated on all children in the held-out country. Ordered by AUC. "
  "Countries where positivity is very low (Gambia, Mauritania, Senegal) have high AUC but small absolute numbers of positive children.", target=A)
rows = []
labs = {"pfpr2000_tertile": "Baseline transmission", "age_group": "Child age", "residence": "Residence", "wealth_quintile": "Wealth quintile", "period": "Survey period", "country": "Country"}
wl = {"1.0": "Poorest", "2.0": "Poorer", "3.0": "Middle", "4.0": "Richer", "5.0": "Richest"}
for t, tl_ in [("Child slept under ITN", "Child slept under an ITN"), ("Household owns >=1 ITN", "Household owns ≥1 ITN"), ("Dwelling sprayed (IRS) in last 12 m", "IRS (IRS-deployed regions)")]:
    rows.append({"cells": [tl_, "", "", "", ""], "group": True})
    s = cz[cz["treatment"] == t]
    for sg in ["overall", "pfpr2000_tertile", "age_group", "residence", "wealth_quintile", "period", "country"]:
        g = s[s["subgroup"] == sg]
        if g.empty: continue
        if sg != "overall":
            rows.append({"cells": [labs[sg], "", "", "", ""], "sub": True})
        for _, q in g.iterrows():
            raw = wl.get(str(q["level"]), str(q["level"]).replace("-", "\u2013").replace(" m", " months").replace("Congo Democratic Republic", "DR Congo"))
            lv = "Overall" if sg == "overall" else ("\u2003" + raw[:1].upper() + raw[1:])
            rows.append({"cells": [lv, n(q["n"]), f(q["treated_pct"]), f"{f(q['rd_pp'], 2)} ({f(q['rd_lo'], 2)} to {f(q['rd_hi'], 2)})", ci(q["rr"], q["rr_lo"], q["rr_hi"])], "bold": sg == "overall"})
T("S4", "Doubly Robust Adjusted Associations of Vector Control With Malaria RDT Positivity, by All Subgroups Including Country",
  ["Exposure and subgroup", "n", "Exposed, %", "Adjusted RD, pp (95% CI)", "Adjusted RR (95% CI)"], rows, [3600, 1200, 1100, 2100, 2000],
  "Subgroup estimates are weighted averages of the doubly robust scores within each subgroup (DR-learner), from the same cross-fitted models as table 5. Subgroups with fewer than 2 000 children, or with no variation in exposure, are not shown. "
  "Country-specific estimates are imprecise in small samples and should be interpreted cautiously.", target=A)
rows = []
for _, r in ov.iterrows():
    tt = r["treatment"].replace("Household owns >=1 ITN", "Household owns ≥1 ITN").replace("Dwelling sprayed (IRS) in last 12 m", "IRS (IRS-deployed regions)").replace("Child slept under ITN", "Child slept under an ITN")
    rr = cz_over.loc[r["treatment"]]
    rows.append({"cells": [tt, f(r["ps_min"], 3), f(r["ps_max"], 3), f(r["pct_trimmed"]), f(r["naive_rd_pp"], 2), f(rr["rd_pp"], 2)]})
T("S5", "Propensity-Score Overlap Diagnostics and Crude Versus Adjusted Risk Differences",
  ["Exposure", "Minimum propensity score", "Maximum propensity score", "Outside 0·02–0·98, %", "Crude RD, pp", "Adjusted RD, pp"], rows, [3000, 1300, 1300, 1300, 1200, 1300],
  "Propensity scores are cross-fitted LightGBM predictions of exposure given the adjustment set. Scores outside 0·02–0·98 were truncated. "
  "Before restriction to IRS-deployed regions, 57·7% of children had IRS propensity scores outside this range, which motivated the restriction.", target=A)
vd = [("Malaria RDT positive (outcome)", "Positive vs negative rapid diagnostic test, children 6–59 months tested", "PR: hml35"),
      ("Slept under ITN", "Child slept under an insecticide-treated net last night", "PR: hml12 (1, 2)"),
      ("Household owns ≥1 ITN", "At least one ITN in the household", "HR: hml10_1–hml10_7"),
      ("Population ITN access", "Share of de facto members who could sleep under an ITN (1 ITN per 2 people)", "HR: hml10_x; PR: hv013"),
      ("IRS in past 12 months", "Dwelling sprayed against mosquitoes in the past 12 months", "HR/PR: hv253"),
      ("Child age; sex", "Age in months; sex", "PR: hc1; hv104"),
      ("Wealth quintile; residence", "Survey-specific wealth index quintile; urban vs rural", "PR: hv270; hv025"),
      ("Household size; children under 5; head sex and age", "De jure household members; number under 5; household head", "PR: hv009; hv014; hv219; hv220"),
      ("Water; sanitation", "Improved vs unimproved (WHO/UNICEF JMP)", "PR: hv201; hv205"),
      ("Electricity; cooking fuel", "Electricity; clean (electricity, LPG, natural gas, biogas) vs solid/other fuel", "PR: hv206; hv226"),
      ("Floor, wall, roof", "Finished vs rudimentary materials", "PR: hv213; hv214; hv215"),
      ("Mother's age, education, parity", "Linked via mother's line number", "IR: v012, v106, v201; PR: hc60"),
      ("Interview month; altitude", "Season of interview; cluster altitude", "PR: hv006; hv040 (GE: ALT_DEM if missing)"),
      ("PfPR₂₋₁₀ (2000, lag 5, survey year)", "P falciparum parasite rate, 2–10-year-olds", "GC: Malaria Atlas Project"),
      ("P falciparum incidence (2000)", "Clinical cases per person-year", "GC: Malaria Atlas Project"),
      ("Rainfall", "Annual rainfall, mm", "GC: CHIRPS"),
      ("Temperature; diurnal range; aridity; wet days", "Climate", "GC: CRU"),
      ("Land surface temperature; vegetation index", "Remote sensing", "GC: MODIS"),
      ("Travel time", "Minutes to nearest high-density urban centre (2015)", "GC: Malaria Atlas Project"),
      ("Night-time lights; population density; human footprint; irrigation", "Urbanisation and land use", "GC: VIIRS; GPW v4; SEDAC; FAO")]
T("S6", "Definitions and Sources of Analysis Variables",
  ["Variable", "Definition", "Source (recode: variable)"], [{"cells": list(r)} for r in vd], [3000, 3900, 2600],
  "PR=household member recode. HR=household recode. IR=women's recode. GE=GPS cluster file. GC=DHS Geospatial Covariate file (Mayala et al, DHS Program, 2018). All DHS/MIS data were obtained under project 249729 from the DHS Program.", target=A)

# ---- S7 tuning, S8 overfitting, figure S1 ----
H("Model development: hyperparameter tuning and overfitting checks", 2, A)
P("Learner selection. Seven learners were chosen to span the main model families used for tabular survey data: two regression models (L2-penalised logistic regression, the conventional epidemiological reference; elastic-net logistic regression, which shrinks and selects among correlated covariates), "
  "bagged trees (random forest), three gradient-boosting implementations that differ in how they grow trees and encode categories (XGBoost, LightGBM and CatBoost, whose ordered boosting limits target leakage from the country variable), "
  "and a multilayer perceptron as a non-tree flexible learner. A stacked super learner tested whether combining them added information. All used the same 43 predictors, survey weights and splits.", target=A)
P("Tuning. Hyperparameters were tuned with Bayesian optimisation (Optuna, tree-structured Parzen estimator, fixed seed, median pruning) using only the 2006–17 surveys, so the 2018–24 test set was never used. "
  "To keep tuning feasible, a random 40% of training-period clusters was used, with three-fold cluster-grouped cross-validation. The objective was survey-weighted log-loss, a proper scoring rule that rewards both discrimination and calibration. "
  "The first trial for each learner was its default configuration, so tuning could only match or improve on it. For boosted models, the number of trees was chosen by early stopping (50 rounds) on the inner validation fold and multiplied by 1·1 for the final refit on more data.", target=A)
SPACE = {"logistic": "C 10⁻³–10", "elasticnet": "C 10⁻³–1; L1 ratio 0·05–0·95", "rf": "Minimum leaf 5–300; features per split 0·1–0·6; sample fraction 0·2–0·7; maximum depth 12–25 or none",
         "xgboost": "Learning rate 0·02–0·2; depth 3–10; minimum child weight 1–200; row and column subsampling; L1/L2 penalties; γ", "lightgbm": "Learning rate 0·02–0·2; leaves 15–255; minimum child samples 20–1000; row and column subsampling; L1/L2 penalties",
         "catboost": "Learning rate 0·03–0·25; depth 4–9; L2 leaf penalty 1–30; bagging temperature 0–1; random strength 0·1–5", "mlp": "Hidden layers (64), (128, 64), (256, 128) or (128, 64, 32); L2 penalty 10⁻⁵–10⁻¹; learning rate 10⁻⁴–10⁻²; batch size 512–2048"}
def fmtp(p):
    out = []
    for k, v in p.items():
        if isinstance(v, float): v = f(v, 3) if abs(v) >= 0.001 else f"{v:.1e}"
        out.append(f"{k.replace('_', ' ')} {v}")
    return "; ".join(out)
rows = []
for m in ["logistic", "elasticnet", "rf", "xgboost", "lightgbm", "catboost", "mlp"]:
    if m not in tun: continue
    v = tun[m]
    rows.append({"cells": [LBL[m], SPACE[m], str(v["n_trials"]), fmtp(v["params"]), f(v["default_logloss"], 4) if v["default_logloss"] else "–", f(v["inner_cv_logloss"], 4),
                           f(v["default_auc"], 3) if v["default_auc"] else "–", f(v["inner_cv_auc"], 3)]})
T("S7", "Hyperparameter Search Spaces, Selected Values and Inner Cross-Validated Performance Before and After Tuning",
  ["Learner", "Search space", "Trials, n", "Selected hyperparameters", "Log-loss, default", "Log-loss, tuned", "AUC, default", "AUC, tuned"], rows,
  [1500, 2600, 650, 3300, 900, 900, 800, 800],
  "Inner three-fold cluster-grouped cross-validation in a random 40% of clusters from the 2006–17 training surveys; all metrics survey-weighted. Lower log-loss is better. "
  "Trial budgets were fixed in advance (10–30 trials per learner, with a time limit); pruned trials are counted. n estimators for boosted models is the early-stopping tree count ×1·1.", target=A, landscape=True)
if gap is not None:
    rows = []
    for m in ["logistic", "elasticnet", "rf", "xgboost", "lightgbm", "catboost", "mlp"]:
        for ver in ["default", "tuned"]:
            r = gap[(gap.model == m) & (gap.version == ver)].iloc[0]
            rows.append({"cells": [LBL[m] if ver == "default" else "", ver.capitalize(), f(r.train_auc, 3), f(r.val_auc, 3), f(r.train_auc - r.val_auc, 3),
                                   f(r.train_logloss, 4), f(r.val_logloss, 4), f(r.val_logloss - r.train_logloss, 4)]})
    T("S8", "Overfitting Diagnostics: Training vs Validation Performance of Each Learner Before and After Tuning",
      ["Learner", "Settings", "AUC, training", "AUC, validation", "AUC gap", "Log-loss, training", "Log-loss, validation", "Log-loss gap"], rows,
      [2300, 1300, 900, 1000, 800, 1000, 1000, 900],
      "Each learner was fitted on the training clusters of the first cluster-grouped fold and evaluated on its own training data (a random 60 000 children) and on the held-out clusters. "
      "A larger gap means the model fits its training data more closely than new clusters. Regression models have little capacity to overfit. For the boosted learners, tuning reduced the gap while keeping validation AUC similar. "
      "Random forests always fit training data closely because each tree is grown deep on a bootstrap sample; the relevant check is validation performance, which improved after tuning.", target=A)
    FIG("S1", F + "FigS1_overfitting.png", "Overfitting Diagnostics for the Prediction Models",
        "(A) Training (open circles) and validation (filled circles) AUC for each learner with default (grey) and tuned (blue) hyperparameters on the first cluster-grouped fold; the label gives the training–validation gap. "
        f"(B) Learning curve for tuned {L(lcv['model'].iat[0])}: AUC on training data (dashed) and held-out clusters (solid) as the share of training clusters increases from 5% to 100%. The narrowing gap and flattening validation curve indicate that more data would add little. "
        "(C) Training (dashed) and validation (solid) log-loss by number of trees for tuned LightGBM (blue) and XGBoost (orange); dotted vertical lines mark the tree counts used. Validation loss had levelled off by these points.", 6.5, target=A)

H("Sensitivity analyses", 2, A)
P("Each sensitivity analysis used the same cross-fitted AIPW estimator, adjustment set and survey weights as the main analysis, changing one element at a time: the outcome (microscopy, in children tested by both methods), "
  "the sample (excluding children given an ACT for a fever in the last 2 weeks, whose HRP2 antigen may persist), the adjustment set (no Malaria Atlas Project layers), or the outcome to negative controls that nets should not affect (diarrhoea and cough in the last 2 weeks, asked in DHS but not in most MIS). "
  "E-values give the minimum strength of association, on the risk-ratio scale, that an unmeasured confounder would need with both the exposure and the outcome to fully explain away the estimate (or its confidence limit closest to the null).", target=A)
EXL = {"itn_use": "Child slept under an ITN last night", "itn_own": "Household owns at least one ITN", "irs": "Dwelling sprayed (IRS) in the last 12 months"}
rows = []
for ex in ["itn_use", "itn_own", "irs"]:
    rows.append({"cells": [EXL[ex], "", "", "", "", "", ""], "group": True})
    for _, r in ST[ST.exposure == ex].iterrows():
        rows.append({"cells": [" " + r.analysis, n(r.n), f(r.treated_pct), f(r.outcome_pct) if r.outcome_pct == r.outcome_pct else "–",
                               ci(r.rd_pp, r.rd_lo, r.rd_hi, 2), ci(r.rr, r.rr_lo, r.rr_hi),
                               f"{f(r.e_point, 2)} ({f(r.e_ci, 2)})" if r.e_point == r.e_point else "–"], "bold": bool(r.kind == "main")})
T("S9", "Sensitivity Analyses for the Associations of Vector Control With Malaria Infection: Doubly Robust (AIPW) Estimates and E-Values",
  ["Analysis", "Children, n", "Exposed, %", "Outcome, %", "Adjusted risk difference, pp (95% CI)", "Adjusted risk ratio (95% CI)", "E-value: estimate (CI limit)"], rows,
  [3300, 1000, 900, 900, 2200, 1700, 1500],
  "Survey-weighted, cross-fitted AIPW estimates with LightGBM nuisance models; 95% CIs from cluster-robust influence functions. The IRS analyses are restricted to survey regions with at least 10% IRS coverage. "
  "Microscopy and RDT rows use the same children, so differences between them reflect the test, not the sample. Outcome % is not shown for the main analyses (see table 5). Negative-control rows are expected to be null; E-values are not given for them. "
  "ACT=artemisinin-based combination therapy. MAP=Malaria Atlas Project. pp=percentage points.", target=A, landscape=True)
rows = []
for k, lab in [("comm_all", "All children (adjusted also for own ITN use)"), ("comm_nonusers", "Children who did not sleep under an ITN"), ("comm_users", "Children who slept under an ITN")]:
    r = SC.loc[k]
    rows.append({"cells": [lab, n(r.n), f(r.treated_pct), f(r.outcome_pct), f(r.naive_rd_pp, 2), ci(r.rd_pp, r.rd_lo, r.rd_hi, 2), ci(r.rr, r.rr_lo, r.rr_hi)]})
T("S10", "Community ITN Coverage (≥50% vs <50% of Other Children in the Cluster Under an ITN) and Malaria RDT Positivity",
  ["Children", "n", "In high-coverage clusters, %", "RDT positive, %", "Crude difference, pp", "Adjusted risk difference, pp (95% CI)", "Adjusted risk ratio (95% CI)"], rows,
  [2700, 1000, 1200, 1000, 1100, 1900, 1600],
  "Community coverage is the leave-one-out share of other children aged 6–59 months in the same cluster who slept under an ITN (clusters with at least four other children). "
  "Estimates are cross-fitted AIPW with the main adjustment set plus IRS. A protective association among non-users would indicate a community (mass) effect; none was detected.", target=A)
rows = []
for m in ["stack", "catboost", "xgboost", "lightgbm", "rf", "mlp", "elasticnet", "logistic"]:
    o, u = RC.loc[(m, "original")], RC.loc[(m, "updated")]
    rows.append({"cells": [LBL[m], f(o.cal_intercept, 2), f(o.cal_slope, 2), f(o.ece, 3), f(u.cal_intercept, 2), f(u.cal_slope, 2), f(u.ece, 3), f(o.brier, 3), f(u.brier, 3), f(nb(m, 0.2), 3)]})
T("S11", "Clinical Utility and Model Updating in the Held-Out Test Set (Surveys 2018–24)",
  ["Model", "Intercept, as trained", "Slope, as trained", "ECE, as trained", "Intercept, updated", "Slope, updated", "ECE, updated", "Brier, as trained", "Brier, updated", "Net benefit at 20%"], rows,
  [2600, 1050, 950, 950, 1050, 950, 950, 950, 950, 1050],
  "Updated models re-estimate the intercept and slope of the logit of predicted risk using other test-period surveys only (five folds grouped by survey), so each survey's predictions are updated without using that survey. "
  "Ideal calibration intercept is 0 and slope 1. ECE=expected calibration error (weighted mean absolute difference between predicted and observed risk across deciles). "
  f"Net benefit at a 20% threshold for testing every child was {f(nb('treat_all', 0.2), 3)}. "
  + (f"Without Malaria Atlas Project layers, LightGBM AUC was {f(NMP.loc['lightgbm', 'cv_auc'], 3)} (cross-validation) and {f(NMP.loc['lightgbm', 'temporal_auc'], 3)} (test set); logistic regression {f(NMP.loc['logistic', 'cv_auc'], 3)} and {f(NMP.loc['logistic', 'temporal_auc'], 3)}." if NMP is not None else ""),
  target=A, landscape=True)
FIG("S2", F + "FigS2_decision_recalibration.png", "Clinical Utility and Recalibration of the Prediction Models in the Held-Out Test Set",
    "(A) Decision curves: survey-weighted net benefit of classifying children as likely RDT positive at each risk threshold, for the super learner (blue), logistic regression (dashed orange) and the other six models (grey), compared with testing every child (dotted) or none (black). "
    "A model is useful where its curve lies above both reference strategies. "
    "(B) Calibration by decile of predicted risk for the super learner and logistic regression, as trained on 2006–17 surveys (dashed, open circles) and after updating the intercept and slope using other test-period surveys (solid, filled squares). The grey diagonal is perfect calibration.", 6.5, target=A)
FIG("S3", F + "FigS3_sensitivity_forest.png", "Robustness of the Associations of Vector Control With Malaria Infection Across Sensitivity Analyses",
    "Doubly robust (AIPW) adjusted risk ratios with 95% CIs on a log scale for (A) child ITN use, (B) household ITN ownership and (C) IRS. The main estimate is a blue diamond and its 95% CI is shaded; "
    "sensitivity analyses are dark grey circles, and negative-control outcomes, which nets should not affect, are grey squares. Values below 1 indicate lower risk with the intervention. Full estimates are in appendix table S9.", 6.5, target=A)

json.dump(doc, open(f"{BASE}/report_content.json", "w"), ensure_ascii=False, indent=1)
print("ok", len(B), len(A))
