"""Detection runs of the revision (D1 to D8), from saved predictions under exclusion rule R1.
Usage: python -I rev1_det_run.py <work_dir> <v3_dir> <sota_dir> <n_proc> <out_dir> <job>      Environment: FOLDS (comma-separated)
  main   : model x scale (items D1, D2), thresholds matched to five false alarm rates (D3), ramp faults and time to first alarm (D4),
           ablation of score and accumulation for the proposed combination (D6, D7), prequential thresholds (D3)
  charts : EWMA weight, CUSUM reference value chosen on the validation quarter, merging gap of alarm episodes (D5)
  preqx  : prequential and validation thresholds of folds 5-10 multiplied by one factor per method and history so that the false alarm
           rate pooled over these folds is the same for all methods (D3)
  half   : scale and threshold from the first half of the validation quarter, evaluation on its second half (D8)
Writes <job>_rows.csv (one row per fold, scenario, method, variant and fault), <job>_win.pkl (one row per injected window) and, for
main, rows42/win42 (windows of 42 days), preq.csv and iec_check.csv into <out_dir>.
"""
import sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev1_det_lib as D
E, L, WIN, SCEN = D.E, D.L, D.WIN, D.SCEN
OUT = Path(sys.argv[5]); JOB = sys.argv[6]; NPROC = int(sys.argv[4])
COMBOS = [(m, sc) for m in ("IEC", "GBM", "NN", "PINN") for sc in ("B", "S", "C0", "BW")] + [(m, "SI") for m in ("GBM", "NN", "PINN")]
STEP = list(E.FAULTS); RAMP14 = [("ramp14_10", "ramp", .10)]
LONG = [("ramp42_10", "ramp", .10), ("derate5_42d", "derate", .05), ("derate10_42d", "derate", .10)]
TARGETS = (.25, .5, 1., 2., 4.)
ABL = [(sk, tk) for sk in ("own", "cross") for tk in ("INST", "EWMA", "CUSUM")]
KEEP = {"IEC+B", "GBM+B", "NN+B", "NN+S", "PINN+S", "PINN+B", "PINN+BW", "GBM+S", "GBM+BW", "NN+BW", "IEC+BW"}
CHART_METHODS = [("PINN", "S"), ("GBM", "B"), ("NN", "B")]; LAMS = (.02, .05, .1, .2); KS = (.25, .5, 1.); GAPS = (12, 24, 48)

def run_main(f):
    G, T_, PC, okT0, ev = D.fold_context(f); ws = D.windows(okT0, f); ws42 = D.windows(okT0, f, 3 * WIN, 300, 450)
    rows, wins, rows42, wins42, rabl, wabl, keep, chk = [], [], [], [], [], [], {}, []
    for s in SCEN:
        B = D.Builder(f, s, G)
        for model, scale in COMBOS:
            sc = B.get(model, scale); name = f"{model}+{scale}"
            if sc is None: continue
            r, w, k = D.chain(sc, ws, T_, PC, STEP + RAMP14, ev, dict(fold=f, scenario=s, method=name, variant="cross+EWMA"), targets=TARGETS, keep="derate5" if name in KEEP else None)
            rows += r; wins += w
            if k is not None: keep[(s, name)] = k
            r, w, _ = D.chain(sc, ws42, T_, PC, LONG, ev, dict(fold=f, scenario=s, method=name, variant="cross+EWMA/42d"), win=3 * WIN); rows42 += r; wins42 += w
        sc = B.get("PINN", "S")
        if sc is not None:
            for sk, tk in ABL:
                r, w, _ = D.chain(sc, ws, T_, PC, STEP, ev, dict(fold=f, scenario=s, method="PINN+S", variant=f"{sk}+{tk}"), acc=(tk, L.LAM, L.K_CUSUM), score=sk); rabl += r; wabl += w
        # recomputed IEC curve against the stored IEC predictions
        PV, PT, _, _ = B.preds("IEC"); mine = D.iec_grids(f, s, G, B.dr)["test"][0]; m = np.isfinite(PT) & np.isfinite(mine)
        chk.append(dict(fold=f, scenario=s, hours=int(m.sum()), max_abs_diff_kw=float(np.abs(PT[m] - mine[m]).max()) if m.any() else np.nan))
        print("fold", f, "scenario", s, "done", flush=True)
    return rows, wins, rows42, wins42, rabl, wabl, keep, chk

def val_det(B, model, sc, wsV, acc, gap=L.MERGE_GAP):
    """Detection rate of a 5 % derating injected into windows of the validation quarter, threshold matched on the validation quarter."""
    V_ = B.G["validation"]; PV, _, SV, _ = B.preds(model); valid = [(i, s0) for (i, s0) in wsV if sc.okV[i, s0:s0 + WIN].sum() >= 100]
    if not valid: return np.nan
    peers = L.loo_median(sc.zV); rel = sc.zV - peers; sd = 1.4826 * np.nanmedian(np.abs(rel - np.nanmedian(rel)))
    base, hist = D.run_stat(rel / sd, *acc); h = D.h_first(*D.far_grid(base, sc.okV, sc.okV.sum(), gap), 1.); bal = base > h
    bV = np.clip(np.digitize(np.nan_to_num(V_["v"]), L.EDGES) - 1, 0, len(L.EDGES) - 2); xs = []
    for i, s0 in valid:
        w = slice(s0, s0 + WIN); r = slice(i, i + 1)
        z = sc.z((V_["P"][i, w] * .95 - PV[i, w])[None], V_["v"][r, w], SV[r, w], sc.okV[r, w], bV[r, w], r)[0]; xs.append((z - peers[i, w]) / sd)
    st0 = tuple(np.array([hh[i, s0 - 1] for (i, s0) in valid]) for hh in hist)
    stw = D.run_stat(np.array(xs), *acc, st0 if st0 else None)[0]
    return float(np.mean([((stw[j] > h) & ~bal[i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(valid)]))

def run_charts(f):
    G, T_, PC, okT0, ev = D.fold_context(f); ws = D.windows(okT0, f); V_ = G["validation"]
    wsV = D.windows(V_["normal"] & (V_["v"] >= 3.5) & (V_["v"] <= 25), f, WIN, 200, 150); rows, wins, vals = [], [], []
    for s in SCEN:
        B = D.Builder(f, s, G)
        for model, scale in CHART_METHODS:
            sc = B.get(model, scale); name = f"{model}+{scale}"
            if sc is None: continue
            variants = [(f"EWMA(lam={x:g})", ("EWMA", x, L.K_CUSUM), L.MERGE_GAP) for x in LAMS] + [(f"CUSUM(k={x:g})", ("CUSUM", L.LAM, x), L.MERGE_GAP) for x in KS] \
                       + [(f"EWMA(lam=0.05)/gap{g}", ("EWMA", L.LAM, L.K_CUSUM), g) for g in GAPS if g != L.MERGE_GAP]
            for lab, acc, gap in variants:
                r, w, _ = D.chain(sc, ws, T_, PC, STEP + RAMP14, ev, dict(fold=f, scenario=s, method=name, variant=lab), acc=acc, gap=gap); rows += r; wins += w
                if "/gap" not in lab: vals.append(dict(fold=f, scenario=s, method=name, variant=lab, val_det5=val_det(B, model, sc, wsV, acc)))
        print("fold", f, "scenario", s, "done", flush=True)
    return rows, wins, vals

def run_preqx(f):
    G, T_, PC, okT0, ev = D.fold_context(f); ws = D.windows(okT0, f); keep = {}; d5 = [x for x in STEP if x[0] == "derate5"]
    for s in SCEN:
        B = D.Builder(f, s, G)
        for name in sorted(KEEP):
            model, scale = name.split("+"); sc = B.get(model, scale)
            if sc is None: continue
            _, _, k = D.chain(sc, ws, T_, PC, d5, ev, dict(fold=f, scenario=s, method=name, variant="cross+EWMA"), keep="derate5")
            if k is not None: keep[(s, name)] = k
    return keep

def preqx(K, folds, first=5, rates=(.5, 1., 2.)):
    """Thresholds of folds first..10 (prequential, validation quarter, matched per fold) as they are and multiplied by one factor c per
    method and history, c being the lowest factor of the grid from which on the pooled rate of false alarm episodes stays at or below the rate."""
    CG = np.exp(np.linspace(np.log(.45), np.log(2.5), 180)); out = []
    def det(k, h): al = k["base"] > h; return float(np.mean([((k["stw"][j] > h) & ~al[i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(k["valid"])]))
    for (s, m) in sorted({key for f in folds for key in K[f]}):
        ff = [f for f in folds if f >= first and (s, m) in K[f]]; H = {}
        for f in ff:
            k = K[f][(s, m)]; prev = [K[g][(s, m)] for g in range(max(1, f - 4), f) if g in K and (s, m) in K[g]]; h = k["hV"]
            if prev:
                allv = np.concatenate([p["base"][p["ok"]] for p in prev]); hours = sum(p["ok"].sum() for p in prev)
                for h in np.unique(np.quantile(allv, np.linspace(.90, .99999, 300))):
                    if sum(L.episodes(p["base"] > h) for p in prev) / hours * 1000 <= L.TARGET_FAR: break
            H[f] = dict(preq=float(h), cal=k["hV"], matched=float(D.h_first(*D.far_grid(k["base"], k["ok"], k["ok"].sum()), 1.)))
        hours = sum(K[f][(s, m)]["ok"].sum() for f in ff)
        for base in ("preq", "cal", "matched"):
            far = np.array([sum(L.episodes(K[f][(s, m)]["base"] > c * H[f][base]) for f in ff) / hours * 1000 for c in CG])
            for lab, c in [("as_is", 1.)] + [(f"pooled_{r:g}", float(D.h_top(CG, far, r))) for r in rates]:
                for f in ff:
                    k = K[f][(s, m)]; h = c * H[f][base]
                    out.append(dict(scenario=s, method=m, base=base, rule=lab, c=c, fold=f, h=h, episodes=L.episodes(k["base"] > h), hours=int(k["ok"].sum()), det5=det(k, h)))
    return pd.DataFrame(out)

HALF = [("IEC", "B"), ("GBM", "B"), ("GBM", "S"), ("NN", "B"), ("NN", "S"), ("PINN", "B"), ("PINN", "S"), ("PINN", "BW"), ("PINN", "C0")]
def run_half(f):
    """Scale and threshold from the first half of the validation quarter, evaluation on the second half; windows with seed 400 + fold.
    Event turbine-quarters: the validation quarter of fold f is the test quarter of fold f - 1."""
    V_ = E.fold_grids(f)["validation"]; n = len(V_["times"]); h = n // 2
    cut = lambda a, b: {k: (v[a:b] if k == "times" else v[:, a:b]) for k, v in V_.items()}
    G8 = {"validation": cut(0, h), "test": cut(h, n)}; T_ = G8["test"]
    trf = E.S[(E.S.fold == f) & (E.S.split == "train") & E.S.is_normal]; PC = {t: E.curve(g) for t, g in trf.groupby("turbine_id")}
    okT0 = T_["normal"] & (T_["v"] >= 3.5) & (T_["v"] <= 25); ev = np.array([(f - 1, t) in D.EVQ for t in range(1, 9)])
    ws = D.windows(okT0, f, WIN, 400, 150); rows = []
    for s in SCEN:
        B = D.Builder(f, s, G8)
        for model, scale in HALF:
            sc = B.get(model, scale)
            if sc is None: continue
            rows += D.chain(sc, ws, T_, PC, STEP, ev, dict(fold=f, scenario=s, method=f"{model}+{scale}", variant="half"))[0]
    print("fold", f, "half done", flush=True); return rows

def preq(K, folds):
    """Prequential threshold from the test statistics of the up to four preceding folds, as in eval_sota_det.py."""
    out = []
    for f in folds:
        for (s, m), k in K[f].items():
            prev = [K[g][(s, m)] for g in range(max(1, f - 4), f) if g in K and (s, m) in K[g]]; h = k["hV"]
            if prev:
                allv = np.concatenate([p["base"][p["ok"]] for p in prev]); hours = sum(p["ok"].sum() for p in prev)
                for h in np.unique(np.quantile(allv, np.linspace(.90, .99999, 300))):
                    if sum(L.episodes(p["base"] > h) for p in prev) / hours * 1000 <= L.TARGET_FAR: break
            for lab, hh in (("cal", k["hV"]), ("preq", h)):
                al = k["base"] > hh; det = np.mean([((k["stw"][j] > hh) & ~al[i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(k["valid"])])
                out.append(dict(fold=f, scenario=s, method=m, threshold=lab, n_prev=len(prev), h=hh, episodes=L.episodes(al), hours=int(k["ok"].sum()), det5=det))
    return pd.DataFrame(out)

if __name__ == "__main__":
    folds = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]; OUT.mkdir(parents=True, exist_ok=True)
    with Pool(min(NPROC, len(folds)), initializer=D.init) as pool: res = pool.map(dict(main=run_main, charts=run_charts, preqx=run_preqx, half=run_half)[JOB], folds, chunksize=1)
    if JOB == "preqx": preqx(dict(zip(folds, res)), folds).to_csv(OUT / "preqx.csv", index=False); print("finished"); sys.exit()
    if JOB == "half": pd.DataFrame([r for x in res for r in x]).to_csv(OUT / "half_rows.csv", index=False); print("finished"); sys.exit()
    cat = lambda k: pd.DataFrame([r for x in res for r in x[k]]); catw = lambda k: pd.concat([w for x in res for w in x[k]], ignore_index=True)
    if JOB == "main":
        cat(0).to_csv(OUT / "main_rows.csv", index=False); catw(1).to_pickle(OUT / "main_win.pkl"); cat(2).to_csv(OUT / "main_rows42.csv", index=False); catw(3).to_pickle(OUT / "main_win42.pkl")
        cat(4).to_csv(OUT / "abl_rows.csv", index=False); catw(5).to_pickle(OUT / "abl_win.pkl"); cat(7).to_csv(OUT / "iec_check.csv", index=False)
        preq({f: x[6] for f, x in zip(folds, res)}, folds).to_csv(OUT / "preq.csv", index=False)
    else:
        cat(0).to_csv(OUT / "charts_rows.csv", index=False); catw(1).to_pickle(OUT / "charts_win.pkl"); cat(2).to_csv(OUT / "charts_val.csv", index=False)
    print("finished")
