"""Decode temperature, dew point and station pressure from section 1 of FM-12 SYNOP reports (OGIMET getsynop lines
'station,YYYY,MM,DD,HH,mm,AAXX ... ='). Returns a frame indexed by time (UTC + 9 h) with T, Td (deg C), ps, slp (hPa)."""
import glob, os
import numpy as np, pandas as pd

def _sgn(g):                                   # 1sTTT / 2sTTT: s = 0 positive, 1 negative
    if len(g) != 5 or not g[1:].isdigit() or g[1] not in "01": return np.nan
    return (-1 if g[1] == "1" else 1) * int(g[2:]) / 10
def _prs(g):                                   # 3PPPP / 4PPPP: tenths of hPa without the thousands digit
    if len(g) != 5 or not g[1:].isdigit(): return np.nan
    v = int(g[1:]) / 10; return v + 1000 if v < 500 else v
def decode(line, st):
    p = line.strip().split(",", 6)
    if len(p) < 7 or p[0] != st or p[5] != "00": return None
    body = p[6].rstrip("=").split()
    if len(body) < 5 or body[0] != "AAXX" or body[2] != st: return None
    tok = body[5:]                             # after AAXX YYGGiw IIiii iRixhVV Nddff
    if tok and tok[0].startswith("00") and len(tok[0]) == 5: tok = tok[1:]
    out = dict(T=np.nan, Td=np.nan, ps=np.nan, slp=np.nan); last = 0
    for g in tok:
        if g in ("333", "444", "555") or g.startswith("222") or len(g) != 5 or not g[0].isdigit(): break
        k = int(g[0])
        if k <= last: break                    # indicators of section 1 are ascending
        last = k
        if k == 1: out["T"] = _sgn(g)
        elif k == 2: out["Td"] = _sgn(g)
        elif k == 3: out["ps"] = _prs(g)
        elif k == 4 and g[1] in "09": out["slp"] = _prs(g)
    return dict(utc=pd.Timestamp(int(p[1]), int(p[2]), int(p[3]), int(p[4])), **out)
def read(raw_dir, st):
    rows = []
    for f in sorted(glob.glob(os.path.join(raw_dir, f"{st}_*.csv"))):
        with open(f, encoding="ascii", errors="replace") as h:
            rows += [r for r in (decode(l, st) for l in h) if r is not None]
    d = pd.DataFrame(rows, columns=["utc", "T", "Td", "ps", "slp"]); d["t"] = d.utc + pd.Timedelta(hours=9); return d.drop_duplicates("t").set_index("t").sort_index()

if __name__ == "__main__":
    import sys
    for st in ("47156", "47174"):
        d = read(sys.argv[1], st)
        if len(d): print(st, len(d), "reports", d.index.min(), "to", d.index.max(), "| missing T", int(d["T"].isna().sum()), "Td", int(d.Td.isna().sum()), "ps", int(d.ps.isna().sum())); print(d.describe().round(2).loc[["min", "50%", "max"]].to_string())
