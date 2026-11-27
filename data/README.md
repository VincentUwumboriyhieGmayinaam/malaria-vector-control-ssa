# Data

No data are stored in this repository (DHS Program terms of use). Everything in this folder except this file is git-ignored.

Expected layout of the raw-data folder (`MALARIA_SSA_RAW`, default `data/raw/`):

```
data/raw/
  <CC><RT><VV>FL.zip   DHS/MIS flat-file recodes, e.g. GHPR8AFL.zip, GHHR8AFL.zip, GHIR8AFL.zip, GHKR8AFL.zip
  <CC>GE<VV>FL.zip     GPS cluster files, e.g. GHGE8AFL.zip
  <CC>GC<VV>FL.zip     Geospatial Covariate files, e.g. GHGC8AFL.zip
```

The list of surveys and the files each contributed is in `docs/Codebook_and_survey_inventory.xlsx`. All derived data are written to `MALARIA_SSA_WORK` (default `work/`), which is also git-ignored.
