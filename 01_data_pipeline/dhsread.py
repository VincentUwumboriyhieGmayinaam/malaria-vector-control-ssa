"""Read DHS flat-format (.DAT) recode files using their Stata dictionary (.DCT)
and value labels (.DO). Handles both dictionary styles DHS ships:
  * 'infix dictionary'  -> explicit  line: start-end  columns (older files)
  * 'infile dictionary' -> sequential %Nf / %Ns widths (newer files)
Only the requested variables are read, so memory stays small.
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd


def _member(z, ext):
    for n in z.namelist():
        if n.upper().endswith(ext):
            return n
    return None


def parse_dct(text):
    """Return (nlines, {var: (line, start0, end0, is_str)})."""
    spec = {}
    lines = text.splitlines()
    head = " ".join(lines[:3]).lower()
    if "infix" in head:
        nlines = 1
        m = re.search(r"(\d+)\s+lines", text)
        if m:
            nlines = int(m.group(1))
        for ln in lines:
            m = re.match(r"\s*(str\d*|byte|int|long|float|double)\s+(\w+)\s+(\d+):\s*(\d+)-\s*(\d+)", ln)
            if m:
                typ, var, line, a, b = m.groups()
                spec[var.lower()] = (int(line), int(a) - 1, int(b), typ.startswith("str"))
            else:
                m = re.match(r"\s*(str\d*|byte|int|long|float|double)\s+(\w+)\s+(\d+):\s*(\d+)\s*$", ln)
                if m:
                    typ, var, line, a = m.groups()
                    spec[var.lower()] = (int(line), int(a) - 1, int(a), typ.startswith("str"))
        return nlines, spec
    # infile style: sequential widths, optional _line(n) / _column(n)
    nlines = 1
    m = re.search(r"_lines\((\d+)\)", text)
    if m:
        nlines = int(m.group(1))
    line, pos = 1, 0
    for ln in lines:
        s = ln.strip()
        m = re.match(r"_line\((\d+)\)", s)
        if m:
            line, pos = int(m.group(1)), 0
            continue
        m = re.match(r"_column\((\d+)\)\s*(.*)$", s)
        if m:
            pos = int(m.group(1)) - 1
            s = m.group(2).strip()
            if not s:
                continue
        m = re.match(r"(str\d*|byte|int|long|float|double)\s+(\w+)\s+%(\d+)(?:\.\d+)?([fsFS])", s)
        if m:
            typ, var, w, k = m.groups()
            w = int(w)
            spec[var.lower()] = (line, pos, pos + w, k.lower() == "s" or typ.startswith("str"))
            pos += w
    return nlines, spec


def parse_labels(text):
    """Return {var: {code: label}} from a DHS .DO file."""
    sets, cur = {}, None
    for ln in text.splitlines():
        m = re.match(r"\s*label define\s+(\w+)", ln)
        if m:
            cur = m.group(1).lower()
            sets.setdefault(cur, {})
            rest = ln[m.end():]
            for c, l in re.findall(r'(-?\d+)\s+"([^"]*)"', rest):
                sets[cur][int(c)] = l
            continue
        m = re.match(r'\s*(-?\d+)\s+"([^"]*)"', ln)
        if m and cur:
            sets[cur][int(m.group(1))] = m.group(2)
            continue
        if ln.strip() and not ln.strip().startswith("*"):
            if "label values" in ln or "label variable" in ln or "#delimit" in ln:
                cur = None
    vals = {}
    for var, setname in re.findall(r"label values\s+(\w+)\s+(\w+)", text):
        vals[var.lower()] = sets.get(setname.lower(), {})
    for k, v in sets.items():
        vals.setdefault(k, v)
    return vals


def read_zip(path, wanted, prefix_match=()):
    """Read variables `wanted` (exact names) plus every variable starting with
    any of `prefix_match` from a DHS flat zip. Missing variables are skipped.
    Returns (DataFrame, labels dict, list of variables found)."""
    z0 = zipfile.ZipFile(path)
    if _member(z0, ".DCT") is None:  # nested zip (e.g. Senegal continuous DHS)
        stem = path.replace("\\", "/").split("/")[-1][:8].upper()
        inner = [n for n in z0.namelist() if n.upper().endswith(".ZIP")]
        pick = [n for n in inner if n.upper().startswith(stem)] or inner
        path = io.BytesIO(z0.read(pick[0]))
    with zipfile.ZipFile(path) as z:
        dct = z.read(_member(z, ".DCT")).decode("latin-1")
        do = _member(z, ".DO")
        labels = parse_labels(z.read(do).decode("latin-1")) if do else {}
        datname = _member(z, ".DAT")
        raw = z.read(datname)
    nlines, spec = parse_dct(dct)
    want = [v for v in wanted if v in spec]
    for p in prefix_match:
        want += [v for v in spec if v.startswith(p) and v not in want]
    # fixed-width parse with numpy views (low memory)
    eol = 2 if b"\r\n" in raw[:100000] else 1
    first = raw.find(b"\n") + 1
    L = first  # record length incl. eol
    out = {}
    ok = False
    if L > 0 and len(raw) % L == 0:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, L)
        ok = bool((arr[:, L - 1] == 10).all())
    if ok:
        if nlines > 1:
            arr = arr[: (arr.shape[0] // nlines) * nlines]
        def col(line, a, b):
            sub = arr[line - 1::nlines, a:b] if nlines > 1 else arr[:, a:b]
            return np.ascontiguousarray(sub).view(f"S{b-a}").ravel()
    else:  # ragged lines: fall back to splitting
        recs = [r.rstrip(b"\r") for r in raw.split(b"\n")]
        if recs and recs[-1] == b"":
            recs = recs[:-1]
        def col(line, a, b):
            rr = recs[line - 1::nlines] if nlines > 1 else recs
            return np.array([r[a:b] for r in rr], dtype=f"S{max(b-a,1)}")
    for v in want:
        line, a, b, is_str = spec[v]
        c = np.char.strip(col(line, a, b))
        if is_str:
            sv = pd.Series(c.astype("U"))
            out[v] = sv.replace("", np.nan)
        else:
            sv = pd.Series(c)
            out[v] = pd.to_numeric(sv.str.decode("latin-1").replace("", np.nan), errors="coerce").astype("float64")
    del raw
    return pd.DataFrame(out), labels, want


def lab(series, labels, var):
    m = labels.get(var, {})
    if not m:
        return series.astype("object")
    return series.map(lambda x: m.get(int(x), str(int(x))) if pd.notna(x) else np.nan)
