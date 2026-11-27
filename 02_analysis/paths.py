"""Central paths. Set the environment variables to point at your own folders.

MALARIA_SSA_RAW   folder with the DHS/MIS recode zips and GE/GC zips downloaded from dhsprogram.com
MALARIA_SSA_WORK  working folder for harmonised data, models and outputs (created if missing)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = os.environ.get("MALARIA_SSA_RAW", str(REPO / "data" / "raw"))
ROOT = os.environ.get("MALARIA_SSA_WORK", str(REPO / "work"))
ML = os.path.join(ROOT, "ml")
for d in (ROOT, ML, os.path.join(ROOT, "out"), os.path.join(ROOT, "final")):
    os.makedirs(d, exist_ok=True)
