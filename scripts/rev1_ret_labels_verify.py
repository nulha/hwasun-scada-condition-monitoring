"""Verification of the written description of the labeling rules. The rules are re-implemented here
from the description (not imported from the code of the earlier work), refitted for every fold on the raw SCADA history from
2015-01-01 to the end of the training window, compared with the frozen thresholds stored by the earlier run, and applied to the
hours of slim.pkl, whose labels they must reproduce.
Usage: python -I rev1_ret_labels_verify.py <work_dir> <dir_with_fold_XX_of_the_earlier_run> <out_dir>   -> labels_verify.csv"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
W, RES, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); pd.set_option("display.width", 250)
RAW = pd.read_pickle(W / "raw_scada.pkl"); S = pd.read_pickle(W / "slim.pkl"); START = pd.Timestamp("2015-01-01")
print("raw history:", RAW.shape, list(RAW.columns), RAW.datetime.min(), RAW.datetime.max())

def type1(w, p, ref): return ((w >= 3.5) & (p <= 0)) | ((w < 3.0) & (p > .05 * ref)) | ((w <= .5) & (p <= 0))
def offset(w, p, r): return w - np.interp(p, r["curve_power"], r["curve_wind"])
def type2(w, p, t1, r):
    f = np.zeros(len(w), bool); o = offset(w, p, r)
    for lo, hi in r["bands"]: f |= ~t1 & (p >= lo) & (p < hi) & (o >= 1.0)
    return f
def fences(values, groups, mask):
    out = {}
    for g in np.unique(groups[mask]):
        v = values[mask & (groups == g)]
        if len(v) >= 30: q1, q3 = np.percentile(v, [25, 75]); out[int(g)] = (q1 - 2 * (q3 - q1), q3 + 2 * (q3 - q1))
    return out

def fit(w, p):
    ref = float(np.quantile(p[p > 0], .999)); step = .02 * ref; cp, cw = [], []
    for lo in np.arange(.02 * ref, .97 * ref, step):                      # reference curve: 40th percentile of the wind speed per power bin, made monotone
        m = (p >= lo) & (p < lo + step)
        if m.sum() >= 30: cp.append(lo + step / 2); cw.append(np.percentile(w[m], 40))
    r = dict(ref=ref, curve_power=cp, curve_wind=np.maximum.accumulate(cw).tolist(), bands=[]); t1 = type1(w, p, ref); o = offset(w, p, r)
    cand = ~t1 & (p > .30 * ref) & (p < .85 * ref) & (o >= 1.5); edges = np.arange(.30 * ref, .85 * ref + 25., 25.)
    s3 = np.convolve(np.histogram(p[cand], bins=edges)[0], np.ones(3), mode="same"); peak = s3 >= max(30, 3 * max(float(np.median(s3)), 1.)); i = 0
    while i < len(peak):                                                  # runs of peak bins, widened by one bin on each side
        if not peak[i]: i += 1; continue
        j = i
        while j + 1 < len(peak) and peak[j + 1]: j += 1
        lo, hi = edges[max(i - 1, 0)], edges[min(j + 2, len(edges) - 1)]; m = ~t1 & (p >= lo) & (p < hi) & (o >= 1.0)
        if m.sum() >= 30 and np.ptp(w[m]) >= 2.0: r["bands"].append((float(lo), float(hi)))
        i = j + 1
    rem = ~t1 & ~type2(w, p, t1, r) & (w >= 3.0)
    r["pf"] = fences(p, np.floor(w / .5).astype(int), rem); r["wf"] = fences(w, np.floor(p / (.02 * ref)).astype(int), rem & (p > 0) & (p < .9 * ref)); return r

def apply(w, p, r):
    t1 = type1(w, p, r["ref"]); t2 = type2(w, p, t1, r); rem = ~t1 & ~t2 & (w >= 3.0); t3 = np.zeros(len(w), bool)
    for values, groups, mask, table in ((p, np.floor(w / .5).astype(int), rem, r["pf"]), (w, np.floor(p / (.02 * r["ref"])).astype(int), rem & (p > 0) & (p < .9 * r["ref"]), r["wf"])):
        for g in np.unique(groups[mask]):
            if int(g) in table: m = mask & (groups == g); t3 |= m & ((values < table[int(g)][0]) | (values > table[int(g)][1]))
    lab = np.full(len(w), "NORMAL", dtype=object); lab[t1] = "CUTIN_ANOMALY"; lab[t2] = "CURTAILMENT"; lab[t3] = "ABNORMAL_DATA"; return lab

rows = []
for fd in sorted(RES.glob("fold_[0-9][0-9]")):
    k = int(fd.name[-2:]); st = json.loads((fd / "cleaning_rules_train_history.json").read_text(encoding="utf-8")); d = S[S.fold == k]; end = d[d.split == "train"].datetime.max()
    assert pd.Timestamp(st["fit_end"]).floor("h") == end, (st["fit_end"], end)
    for t in range(1, 9):
        h = RAW[(RAW.turbine_id == t) & (RAW.datetime >= START) & (RAW.datetime <= pd.Timestamp(st["fit_end"]))]; r = fit(h.wind_speed_mps.to_numpy(float), h.power_kw.to_numpy(float)); u = st["units"][str(t)]
        dmax = lambda a, b: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) if len(a) == len(b) and len(a) else (0. if len(a) == len(b) else np.inf)
        fd_ = lambda mine, stored: max([dmax(mine[g], stored[str(g)]) for g in mine] or [0.]) if set(map(str, mine)) == set(stored) else np.inf
        x = d[d.turbine_id == t]; lab = apply(x.wind_speed_mps.to_numpy(float), x.power_kw.to_numpy(float), r); same = lab == x.final_label.to_numpy()
        rows.append(dict(fold=k, turbine=t, history_hours=len(h), history_hours_stored=u["n_history"], d_reference_kw=abs(r["ref"] - u["observed_reference_kw"]), d_curve=max(dmax(r["curve_power"], u["curve_power"]), dmax(r["curve_wind"], u["curve_wind"])),
                         d_bands=dmax(sum(r["bands"], ()), sum(map(tuple, u["plateau_bands"]), ())), d_power_fences=fd_(r["pf"], u["power_fences"]), d_wind_fences=fd_(r["wf"], u["wind_fences"]),
                         hours=len(x), labels_equal=int(same.sum()), **{f"equal_{s}": int(same[(x.split == s).to_numpy()].sum()) for s in ("train", "validation", "test")}, **{f"hours_{s}": int((x.split == s).sum()) for s in ("train", "validation", "test")}))
R = pd.DataFrame(rows); R.to_csv(OUT / "labels_verify.csv", index=False)
print(R.groupby("fold").agg(history=("history_hours", "sum"), history_stored=("history_hours_stored", "sum"), d_ref=("d_reference_kw", "max"), d_curve=("d_curve", "max"), d_bands=("d_bands", "max"),
                            d_pf=("d_power_fences", "max"), d_wf=("d_wind_fences", "max"), hours=("hours", "sum"), equal=("labels_equal", "sum")).to_string())
print(f"thresholds: largest difference to the stored rules {R[['d_reference_kw', 'd_curve', 'd_bands', 'd_power_fences', 'd_wind_fences']].max().max():.3g}")
print(f"labels: {R.labels_equal.sum()} of {R.hours.sum()} hours equal to slim.pkl ({R.labels_equal.sum() / R.hours.sum() * 100:.4f} %); by split:", {s: f"{R['equal_' + s].sum()}/{R['hours_' + s].sum()}" for s in ("train", "validation", "test")})
