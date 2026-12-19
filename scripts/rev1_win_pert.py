"""D11: changes of the wind-speed input shared by
rev1_win_preds.py (predictions at the changed input) and rev1_win_run.py (detection).
  d<delta>  anemometer that over-reads by delta m/s: input v + delta
  e<eps>    reading changed by the relative amount eps (in %): input v (1 + eps); eps = 0 is the key "base" (unchanged input)"""
DELTA = (.3, .5, 1.); EPS = (-.02, -.01, -.005, 0., .005, .01, .02)
def dkey(d): return f"d{d:g}"
def ekey(e): return "base" if e == 0 else f"e{e * 100:+g}"
VFUN = {"base": lambda v: v}
for _d in DELTA: VFUN[dkey(_d)] = lambda v, d=_d: v + d
for _e in EPS:
    if _e: VFUN[ekey(_e)] = lambda v, e=_e: v * (1 + e)
KEYS = list(VFUN)
