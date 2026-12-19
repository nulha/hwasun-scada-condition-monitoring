"""Tables of the detection analyses of the revision, part 2 (D3, D4, D5 and D8) from the outputs of rev1_det_run.py.
Usage: python -I rev1_det_tables2.py <det_out_dir>
Writes <det_out_dir>/tables/*.csv, tables_part2.json and tables_part2.md.
"""
import sys, os, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev1_det_stats as ST
OUT = Path(sys.argv[1]); T = OUT / "tables"; T.mkdir(exist_ok=True)
SC = ["w2", "m1", "m3", "m6", "m12", "full"]; SN = {"w2": "2주", "m1": "1개월", "m3": "3개월", "m6": "6개월", "m12": "12개월", "full": "24개월"}
F11 = ["derate3", "derate5", "derate10", "cap95", "cap90", "cap85", "anemo0.3", "anemo0.5", "anemo1.0", "yaw10", "yaw20"]
MAIN = ["IEC+B", "GBM+B", "NN+B", "NN+S", "PINN+S"]; EXTRA = ["PINN+B", "GBM+S", "PINN+BW", "IEC+BW"]; TG = ["0.25", "0.5", "1", "2", "4"]
MD = {}

def md(key, df, title, index=True, nd=3):
    d = df.reset_index() if index else df.copy()
    fmt = lambda x: "" if (isinstance(x, float) and np.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x))
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "|".join("---" for _ in d.columns) + "|"] + ["| " + " | ".join(fmt(x) for x in r) + " |" for r in d.itertuples(index=False)]
    MD[key] = f"**{title}**\n\n" + "\n".join(lines); df.to_csv(T / f"{key}.csv", index=index)

def fdiff(a, b):
    """a, b: fold rates indexed by (fold, scenario); mean over the scenarios per fold, then statistics over the folds."""
    d = (a - b).dropna(); df = d.groupby("fold").mean(); m, lo, hi, _ = ST.fold_ci(df); alo, ahi = ST.adj_ci(df)
    return dict(a=a.reindex(d.index).mean(), b=b.reindex(d.index).mean(), delta=m, lo=lo, hi=hi, adj_lo=alo, adj_hi=ahi, p_t=ST.ttest(df), p_sign=ST.signflip(df),
                folds_pos=int((df > 0).sum()), folds=len(df))

def cell(R, method, col, faults, scens=SC, variant=None):
    q = R[(R.method == method) & R.fault.isin(faults) & R.scenario.isin(scens)]
    if variant is not None: q = q[q.variant == variant]
    return q.groupby(["fold", "scenario"])[col].mean()

M = pd.read_csv(OUT / "main_rows.csv"); W = pd.read_pickle(OUT / "main_win.pkl")

# D2: the proposed combination against the re-weighting controls
rows = []
for faults, lab in ((["derate5"], "derate5"), (F11, "mean11"), (["ramp14_10"], "ramp14_10")):
    for other in ("PINN+BW", "PINN+C0", "PINN+SI", "IEC+BW", "IEC+C0", "NN+BW", "GBM+BW", "GBM+S", "GBM+C0", "GBM+B", "IEC+B"):
        for col, dl in (("det_@1", "전체"), ("det_@1x_ne", "이벤트 터빈-분기 제외")):
            rows.append(dict(comparison=f"PINN+S - {other}", fault=lab, data=dl) | fdiff(cell(M, "PINN+S", col, faults), cell(M, other, col, faults)))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); md("d2_proposed_vs_controls", R, "제안 조합(PINN+S)과 재가중 대조군·비교 방법의 차이, 6개 이력 평균 (폴드 블록 95 % 구간)", index=False)

# D3: detection rate against false alarm rate
for key, faults, lab in (("d3_curve_det5", ["derate5"], "5 % 출력 저감"), ("d3_curve_mean11", F11, "11개 결함 평균")):
    q = M[M.fault.isin(faults) & M.method.isin(MAIN + EXTRA)]
    long = q.groupby(["method", "scenario"])[[f"det_t{t}" for t in TG]].mean().rename(columns=lambda c: c.replace("det_t", "")).reset_index()
    long.to_csv(T / f"{key}_by_history.csv", index=False)
    pooled = q.groupby("method")[[f"det_t{t}" for t in TG]].mean().rename(columns=lambda c: c.replace("det_t", "")).reindex(MAIN + EXTRA)
    md(key, pooled, f"{lab} 검출률, 목표 오경보율(1000 h당 경보 건수)별, 6개 이력 평균")
    for s in SC:
        md(f"{key}_{s}", long[long.scenario == s].set_index("method").drop(columns="scenario").reindex(MAIN + EXTRA), f"{lab} 검출률, 목표 오경보율별, 학습 이력 {SN[s]}")
q = M[(M.fault == "derate5") & M.method.isin(MAIN + EXTRA)]
real = pd.concat([q.groupby("method")[[f"far_t{t}" for t in TG]].mean().rename(columns=lambda c: "실현율 " + c.replace("far_t", "")),
                  (100 * q.groupby("method")[[f"share_t{t}" for t in TG]].mean()).rename(columns=lambda c: "경보시간 % " + c.replace("share_t", ""))], axis=1).reindex(MAIN + EXTRA)
md("d3_realized", real, "목표 오경보율별 실현 오경보율(1000 h당 건수)과 경보 상태 시간 비율(%), 폴드·이력 평균", nd=2)
chk = M[M.fault.isin(F11)]; d = (chk["det_t1"] - chk["det_@1"]).abs(); dh = (chk["h_t1"] / chk["h_@1"] - 1).abs()
rr = chk["h_t1"] / chk["h_@1"]
md("d3_rule_check", pd.DataFrame([dict(rows=len(chk), same_threshold_share=float((dh < 1e-9).mean()), top_lower_share=float((rr < 1 - 1e-9).mean()), top_higher_share=float((rr > 1 + 1e-9).mean()),
                                       max_abs_det_diff=float(d.max()), mean_abs_det_diff=float(d.mean()), mean_det_published_rule=float(chk["det_@1"].mean()), mean_det_top_rule=float(chk["det_t1"].mean()))]),
   "목표 1건/1000 h에서 제출본 규칙(@1)과 확장 격자 규칙(t1)의 차이", index=False, nd=4)
c5 = M[(M.fault == "derate5") & M.method.isin(MAIN + EXTRA)]
rc = pd.concat([c5.pivot_table(index="method", columns="scenario", values="det_@1")[SC].rename(columns=lambda s: SN[s] + " 제출본"), c5.pivot_table(index="method", columns="scenario", values="det_t1")[SC].rename(columns=lambda s: SN[s] + " 확장")], axis=1).reindex(MAIN + EXTRA)
md("d3_rule_check_methods", rc[[SN[s] + k for s in SC for k in (" 제출본", " 확장")]], "5 % 출력 저감, 목표 1건/1000 h: 제출본 규칙과 확장 격자 규칙의 검출률")
# rank of the main methods per target and history, and the paired differences of the proposed combination
rk = []
for faults, lab in ((["derate5"], "derate5"), (F11, "mean11")):
    q = M[M.fault.isin(faults) & M.method.isin(MAIN)].groupby(["scenario", "method"])[[f"det_t{t}" for t in TG]].mean()
    for s in SC:
        x = q.loc[s]
        for t in TG:
            r = x[f"det_t{t}"].rank(ascending=False, method="min"); rk.append(dict(fault=lab, history=SN[s], target=t, best=x[f"det_t{t}"].idxmax(), **{m: int(r[m]) for m in MAIN}))
rk = pd.DataFrame(rk); md("d3_rank", rk, "주요 5개 방법의 순위(1 = 최고), 목표 오경보율·이력별", index=False)
rs = rk.groupby(["fault", "target"])[MAIN].mean().round(2); rs["PINN+S 1위 횟수(6개 이력)"] = rk.groupby(["fault", "target"]).apply(lambda g: int((g["PINN+S"] == 1).sum()), include_groups=False)
rs["GBM+B 1위 횟수"] = rk.groupby(["fault", "target"]).apply(lambda g: int((g["GBM+B"] == 1).sum()), include_groups=False)
md("d3_rank_summary", rs.reindex([(f, t) for f in ("derate5", "mean11") for t in TG]), "평균 순위(6개 이력)와 1위 횟수, 목표 오경보율별", nd=2)
rows = []
for faults, lab in ((["derate5"], "derate5"), (F11, "mean11")):
    for other in ("GBM+B", "NN+S", "NN+B", "IEC+B"):
        for t in TG:
            for scens, hl in [(SC, "6개 이력 평균"), (["w2", "m1", "m3", "m6"], "2주~6개월"), (["m12", "full"], "12·24개월")]:
                rows.append(dict(comparison=f"PINN+S - {other}", fault=lab, target=t, history=hl) | fdiff(cell(M, "PINN+S", f"det_t{t}", faults, scens), cell(M, other, f"det_t{t}", faults, scens)))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); md("d3_diff_by_target", R, "제안 조합과 비교 방법의 검출률 차이, 목표 오경보율별 (폴드 블록 95 % 구간)", index=False)
rows = []
for other in ("NN+S", "GBM+B"):
    for s in SC:
        rows.append(dict(comparison=f"PINN+S - {other}", history=SN[s], rule="제출본 규칙 @1") | fdiff(cell(M, "PINN+S", "det_@1", ["derate5"], [s]), cell(M, other, "det_@1", ["derate5"], [s])))
        for t in TG: rows.append(dict(comparison=f"PINN+S - {other}", history=SN[s], rule=f"확장 격자, 목표 {t}") | fdiff(cell(M, "PINN+S", f"det_t{t}", ["derate5"], [s]), cell(M, other, f"det_t{t}", ["derate5"], [s])))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); md("d3_diff_by_target_history", R, "5 % 출력 저감: 학습 이력별 차이, 임계값 규칙·목표 오경보율별 (폴드 블록 95 % 구간)", index=False)

# matched against deployable thresholds: thresholds of folds 5-10 at a common pooled false alarm rate
X = pd.read_csv(OUT / "preqx.csv"); KEEP = ["IEC+B", "GBM+B", "NN+B", "NN+S", "PINN+S", "PINN+B", "GBM+S", "PINN+BW", "IEC+BW", "GBM+BW", "NN+BW"]
LAB = {("matched", "as_is"): "분기별 맞춤(표 2 정의)", ("preq", "as_is"): "사전순차, 그대로(표 3)", ("preq", "pooled_1"): "사전순차, 합산 1.0건으로 조정",
       ("preq", "pooled_0.5"): "사전순차, 합산 0.5건", ("preq", "pooled_2"): "사전순차, 합산 2.0건", ("cal", "as_is"): "검증 분기, 그대로(표 3)", ("cal", "pooled_1"): "검증 분기, 합산 1.0건으로 조정"}
def px(base, rule, what):
    q = X[(X.base == base) & (X.rule == rule)]
    if what == "det": return q.pivot_table(index="method", columns="scenario", values="det5").reindex(KEEP)[SC]
    if what == "c": return q.pivot_table(index="method", columns="scenario", values="c").reindex(KEEP)[SC]
    g = q.groupby(["method", "scenario"])[["episodes", "hours"]].sum(); return (g.episodes / g.hours * 1000).unstack().reindex(KEEP)[SC]
for (base, rule), lab in LAB.items():
    md(f"d3_t3_det_{base}_{rule}", px(base, rule, "det").rename(columns=SN), f"5 % 출력 저감 검출률, 폴드 5–10 평균: {lab}")
    md(f"d3_t3_far_{base}_{rule}", px(base, rule, "far").rename(columns=SN), f"실현 오경보율(폴드 5–10 합산, 1000 h당 건수): {lab}", nd=2)
md("d3_t3_factor_preq", px("preq", "pooled_1", "c").rename(columns=SN), "사전순차 임계값에 곱한 계수(합산 오경보율 1.0건에 맞춤)", nd=2)
rows = []
for s in SC:
    for (base, rule), lab in LAB.items():
        q = X[(X.base == base) & (X.rule == rule) & (X.scenario == s)]; g = lambda m: q[q.method == m].set_index(["fold", "scenario"]).det5
        far = lambda m: q[q.method == m].episodes.sum() / q[q.method == m].hours.sum() * 1000
        for a, b in (("NN+S", "PINN+S"), ("GBM+B", "PINN+S")):
            rows.append(dict(history=SN[s], threshold=lab, comparison=f"{a} - {b}", far_a=far(a), far_b=far(b)) | fdiff(g(a), g(b)))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); md("d3_t3_pairs", R, "임계값 규칙별 두 방법의 차이, 폴드 5–10 (a − b; 폴드 블록 95 % 구간, 폴드 6개)", index=False)
q = X[(X.scenario == "w2") & X.method.isin(["NN+S", "PINN+S"]) & (X.rule == "as_is")].assign(far=lambda d: d.episodes / d.hours * 1000)
fd = q.pivot_table(index=["base", "fold"], columns="method", values=["h", "far", "det5"]); fd.columns = [f"{a} {b}" for a, b in fd.columns]
md("d3_t3_w2_folds", fd.rename(index={"cal": "검증 분기", "preq": "사전순차", "matched": "분기별 맞춤"}), "학습 이력 2주, 폴드별 임계값·실현 오경보율·검출률 (NN+S와 PINN+S)")
# transfer of the threshold between quarters: ratio of the deployable threshold to the threshold matched in the quarter itself
a = X[X.rule == "as_is"].pivot_table(index=["method", "scenario", "fold"], columns="base", values="h"); far = X[X.rule == "as_is"].assign(far=lambda d: d.episodes / d.hours * 1000).pivot_table(index=["method", "scenario", "fold"], columns="base", values="far")
tr = pd.DataFrame({"log_ratio_preq": np.log(a.preq / a.matched), "log_ratio_cal": np.log(a.cal / a.matched), "far_preq": far.preq, "far_cal": far.cal}).reset_index()
g = tr.groupby(["method", "scenario"]); ts = pd.DataFrame({"사전순차/맞춤 비율(기하평균)": np.exp(g.log_ratio_preq.mean()), "로그비 표준편차": g.log_ratio_preq.std(), "폴드별 오경보율 최소": g.far_preq.min(), "최대": g.far_preq.max(),
                                                           "오경보 0건 폴드 수": g.far_preq.apply(lambda x: int((x == 0).sum()))}).reset_index()
ts.to_csv(T / "d3_t3_transfer_long.csv", index=False)
for c, k, tt in (("로그비 표준편차", "d3_t3_transfer_sd", "사전순차 임계값의 분기 간 전이 오차: log(사전순차 임계값 / 분기별 맞춤 임계값)의 폴드 간 표준편차 (폴드 5–10)"),
                 ("사전순차/맞춤 비율(기하평균)", "d3_t3_transfer_ratio", "사전순차 임계값 / 분기별 맞춤 임계값의 기하평균 (폴드 5–10)")):
    md(k, ts.pivot(index="method", columns="scenario", values=c).reindex(KEEP)[SC].rename(columns=SN), tt, nd=2)
md("d3_t3_transfer_w2", ts[ts.scenario == "w2"].set_index("method").drop(columns="scenario").reindex(KEEP), "학습 이력 2주: 사전순차 임계값의 전이 (폴드 5–10)", nd=2)

# D4: gradual faults and time to first alarm
W42 = pd.read_pickle(OUT / "main_win42.pkl"); M42 = pd.read_csv(OUT / "main_rows42.csv"); D4M = MAIN + ["PINN+BW", "GBM+S"]
def delay_table(Wx, faults, days, wlen, methods=D4M, scens=SC):
    rows = []
    for m in methods:
        for f in faults:
            q = Wx[(Wx.method == m) & (Wx.fault == f) & Wx.scenario.isin(scens)]; dl = q["delay_@1"]; hit = q["hit_@1"]
            r = {"method": m, "fault": f, "windows": len(q), "검출률": q.assign(h=hit).groupby(["fold", "scenario"]).h.mean().groupby("fold").mean().mean()}
            for dd in days: r[f"{dd}일 이내"] = q.assign(h=hit & (dl < dd * 24)).groupby(["fold", "scenario"]).h.mean().groupby("fold").mean().mean()
            x = dl[hit] / 24; r |= {"지연 Q1(일)": x.quantile(.25), "지연 중앙값(일)": x.median(), "지연 Q3(일)": x.quantile(.75)}
            if "ramp" in f: r["첫 경보 시 저감(%) 중앙값"] = 10 * (dl[hit] / wlen).median()
            rows.append(r)
    return pd.DataFrame(rows)
F14 = ["derate3", "derate5", "derate10", "ramp14_10"]; F42 = ["derate5_42d", "derate10_42d", "ramp42_10"]
d14 = delay_table(W, F14, (3, 7, 14), 336); md("d4_delay_14d", d14, "14일 창: 검출률과 첫 경보까지의 시간 (6개 이력 합산; ‘n일 이내’는 전체 창 대비 비율)", index=False, nd=2)
d42 = delay_table(W42, F42, (3, 7, 14, 28, 42), 1008); md("d4_delay_42d", d42, "42일 창: 검출률과 첫 경보까지의 시간 (6개 이력 합산)", index=False, nd=2)
bh = pd.concat([delay_table(W, F14, (3, 7, 14), 336, ["PINN+S", "GBM+B"], [s]).assign(history=SN[s]) for s in SC]); md("d4_delay_14d_by_history", bh, "14일 창, 학습 이력별 (PINN+S, GBM+B)", index=False, nd=2)
bh = pd.concat([delay_table(W42, F42, (7, 14, 28, 42), 1008, ["PINN+S", "GBM+B"], [s]).assign(history=SN[s]) for s in SC]); md("d4_delay_42d_by_history", bh, "42일 창, 학습 이력별 (PINN+S, GBM+B)", index=False, nd=2)
rows = []
for f in ("ramp14_10", "derate10", "derate5"):
    for other in ("GBM+B", "NN+S", "NN+B", "IEC+B", "PINN+BW"): rows.append(dict(comparison=f"PINN+S - {other}", fault=f, window="14일") | fdiff(cell(M, "PINN+S", "det_@1", [f]), cell(M, other, "det_@1", [f])))
for f in F42:
    for other in ("GBM+B", "NN+S", "NN+B", "IEC+B", "PINN+BW"): rows.append(dict(comparison=f"PINN+S - {other}", fault=f, window="42일") | fdiff(cell(M42, "PINN+S", "det_@1", [f]), cell(M42, other, "det_@1", [f])))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); md("d4_diff", R, "점진형·계단형 결함에서 제안 조합과의 차이 (6개 이력 평균, 폴드 블록 95 % 구간)", index=False)

# D5: chart parameters
C = pd.read_csv(OUT / "charts_rows.csv"); CV = pd.read_csv(OUT / "charts_val.csv"); CM = ["PINN+S", "GBM+B", "NN+B"]
EW = [f"EWMA(lam={x})" for x in ("0.02", "0.05", "0.1", "0.2")]; CU = [f"CUSUM(k={x})" for x in ("0.25", "0.5", "1")]; DEF = {"EWMA": "EWMA(lam=0.05)", "CUSUM": "CUSUM(k=0.5)"}
def by_variant(variants, faults, col="det_@1"):
    q = C[C.variant.isin(variants) & C.fault.isin(faults)]; x = q.pivot_table(index=["method", "variant"], columns="scenario", values=col)[SC].rename(columns=SN); x["6개 이력 평균"] = x.mean(axis=1)
    return x.reindex([(m, v) for m in CM for v in variants])
md("d5_ewma_det5", by_variant(EW, ["derate5"]), "EWMA 가중치 λ별 5 % 출력 저감 검출률 (맞춤 임계값)"); md("d5_ewma_mean11", by_variant(EW, F11), "EWMA 가중치 λ별 11개 결함 평균 검출률")
md("d5_ewma_ramp", by_variant(EW, ["ramp14_10"]), "EWMA 가중치 λ별 14일 램프(0→10 %) 검출률")
md("d5_cusum_det5", by_variant(CU, ["derate5"]), "CUSUM 기준값 k별 5 % 출력 저감 검출률 (고정 k)"); md("d5_cusum_mean11", by_variant(CU, F11), "CUSUM 기준값 k별 11개 결함 평균 검출률 (고정 k)")
def choose(kind):
    """Per fold, history and method: the variant with the highest detection of the 5 % derating injected into the validation quarter; ties -> closest to the default."""
    opts = EW if kind == "EWMA" else CU; par = lambda v: float(v.split("=")[1].rstrip(")")); d0 = par(DEF[kind]); out = []
    for (f, s, m), g in CV[CV.variant.isin(opts)].groupby(["fold", "scenario", "method"]):
        g = g.dropna(subset=["val_det5"])
        if len(g) == 0: out.append(dict(fold=f, scenario=s, method=m, variant=DEF[kind], val_det5=np.nan)); continue
        g = g.assign(dist=[abs(par(v) - d0) for v in g.variant]).sort_values(["val_det5", "dist"], ascending=[False, True]); out.append(dict(fold=f, scenario=s, method=m, variant=g.variant.iloc[0], val_det5=g.val_det5.iloc[0]))
    return pd.DataFrame(out)
rows, picks = [], []
for kind in ("CUSUM", "EWMA"):
    ch = choose(kind); picks.append(ch.assign(chart=kind)); tuned = C.merge(ch[["fold", "scenario", "method", "variant"]], on=["fold", "scenario", "method", "variant"]).assign(variant=f"{kind} 검증 선택")
    for faults, lab in ((["derate5"], "derate5"), (F11, "mean11"), (["ramp14_10"], "ramp14_10")):
        for m in CM:
            for scens, hl in [([s], SN[s]) for s in SC] + [(SC, "6개 이력 평균")]:
                tn = cell(tuned, m, "det_@1", faults, scens); ew = cell(C, m, "det_@1", faults, scens, DEF["EWMA"]); fx = cell(C, m, "det_@1", faults, scens, DEF[kind])
                if kind == "CUSUM":
                    rows.append(dict(comparison="CUSUM(검증 선택 k) - EWMA(0.05)", method=m, fault=lab, history=hl) | fdiff(tn, ew))
                    rows.append(dict(comparison="CUSUM(k=0.5) - EWMA(0.05)", method=m, fault=lab, history=hl) | fdiff(fx, ew))
                    rows.append(dict(comparison="CUSUM(검증 선택 k) - CUSUM(k=0.5)", method=m, fault=lab, history=hl) | fdiff(tn, fx))
                else: rows.append(dict(comparison="EWMA(검증 선택 λ) - EWMA(0.05)", method=m, fault=lab, history=hl) | fdiff(tn, ew))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); R.to_csv(T / "d5_tuned_all.csv", index=False)
md("d5_tuned_pooled", R[R.history == "6개 이력 평균"], "검증 분기에서 고른 차트 매개변수의 시험 분기 검출률 (6개 이력 평균; a − b, 폴드 블록 95 % 구간)", index=False)
md("d5_tuned_det5_by_history", R[(R.fault == "derate5") & (R.history != "6개 이력 평균") & R.comparison.isin(["CUSUM(검증 선택 k) - EWMA(0.05)", "EWMA(검증 선택 λ) - EWMA(0.05)"])],
   "검증 분기에서 고른 매개변수, 5 % 출력 저감, 학습 이력별", index=False)
pk = pd.concat(picks); pc = pk.groupby(["chart", "method", "variant"]).size().unstack("method").fillna(0).astype(int); md("d5_picks", pc, "검증 분기에서 선택된 매개변수의 횟수 (폴드 × 이력 60개 중)")
pk.to_csv(T / "d5_picks_long.csv", index=False)
GP = ["EWMA(lam=0.05)/gap12", "EWMA(lam=0.05)", "EWMA(lam=0.05)/gap48"]; GN = dict(zip(GP, ["12 h", "24 h", "48 h"]))
g5 = by_variant(GP, ["derate5"]).rename(index=GN, level=1); md("d5_gap_det5", g5, "경보 병합 간격별 5 % 출력 저감 검출률 (간격마다 임계값을 다시 맞춤)")
g11 = by_variant(GP, F11).rename(index=GN, level=1); md("d5_gap_mean11", g11, "경보 병합 간격별 11개 결함 평균 검출률")
q = C[C.variant.isin(GP) & (C.fault == "derate5")]; gh = q.groupby(["method", "variant"])[["h_@1", "far_@1", "share_@1"]].mean().reindex([(m, v) for m in CM for v in GP]).rename(index=GN, level=1)
gh["share_@1"] *= 100; md("d5_gap_threshold", gh.rename(columns={"h_@1": "임계값", "far_@1": "실현 오경보율", "share_@1": "경보시간 %"}), "병합 간격별 맞춤 임계값·실현 오경보율·경보 상태 시간 비율 (평균)", nd=2)
rows = []
for m in CM:
    for v in ("EWMA(lam=0.05)/gap12", "EWMA(lam=0.05)/gap48", "EWMA(lam=0.02)", "EWMA(lam=0.1)", "EWMA(lam=0.2)"):
        for faults, lab in ((["derate5"], "derate5"), (F11, "mean11")): rows.append(dict(comparison=f"{v} - EWMA(0.05), 24 h", method=m, fault=lab) | fdiff(cell(C, m, "det_@1", faults, SC, v), cell(C, m, "det_@1", faults, SC, DEF["EWMA"])))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); md("d5_fixed_diffs", R, "고정 매개변수 변경의 효과 (6개 이력 평균, 폴드 블록 95 % 구간)", index=False)
# does the comparison between the methods depend on the chart setting?
rows = []
for v in EW + CU + ["EWMA(lam=0.05)/gap12", "EWMA(lam=0.05)/gap48"]:
    for other in ("GBM+B", "NN+B"):
        for faults, lab in ((["derate5"], "derate5"), (F11, "mean11")): rows.append(dict(setting=v, comparison=f"PINN+S - {other}", fault=lab) | fdiff(cell(C, "PINN+S", "det_@1", faults, SC, v), cell(C, other, "det_@1", faults, SC, v)))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); md("d5_method_diff_by_setting", R, "차트 설정별 제안 조합과 비교 방법의 차이 (6개 이력 평균)", index=False)

# D8: first half of the validation quarter for scale and threshold, second half for evaluation
H = pd.read_csv(OUT / "half_rows.csv"); HM = ["IEC+B", "GBM+B", "GBM+S", "NN+B", "NN+S", "PINN+B", "PINN+S", "PINN+BW", "PINN+C0"]; S5 = ["w2", "m1", "m3", "m6", "m12"]
def hw(col, faults, src=H): x = src[src.fault.isin(faults) & src.method.isin(HM)].pivot_table(index="method", columns="scenario", values=col).reindex(HM)[SC].rename(columns=SN); return x
md("d8_det5", hw("det_@1", ["derate5"]), "검증 분기 후반부 평가(전반부에서 스케일 추정): 5 % 출력 저감 검출률, 후반부에 맞춘 임계값"); md("d8_mean11", hw("det_@1", F11), "같은 설계, 11개 결함 평균")
md("d8_det5_standard", hw("det_@1", ["derate5"], M), "비교: 표준 설계(검증 분기 전체에서 스케일, 시험 분기 평가)의 같은 방법")
md("d8_cal_det5", hw("det_cal", ["derate5"]), "같은 설계, 전반부에서 정한 임계값으로 본 5 % 출력 저감 검출률"); md("d8_cal_far", hw("far_cal", ["derate5"]), "같은 설계, 전반부 임계값의 후반부 실현 오경보율 (1000 h당 건수, 폴드 평균)", nd=2)
md("d8_counts", H[H.fault == "derate5"].groupby("fold").agg(windows=("n_win", "median"), scored_hours=("hours", "median")).astype(int), "후반부의 주입 창 수와 채점 시간(폴드별 중앙값)")
rows = []
PAIRS = [("PINN+S", "NN+S"), ("PINN+B", "NN+B"), ("PINN+S", "GBM+B"), ("PINN+S", "GBM+S"), ("PINN+S", "PINN+B"), ("NN+S", "NN+B"), ("GBM+S", "GBM+B"), ("PINN+BW", "PINN+S"), ("PINN+C0", "PINN+S")]
for a, b in PAIRS:
    for faults, lab in ((["derate5"], "derate5"), (F11, "mean11")):
        for scens, hl in [([s], SN[s]) for s in SC] + [(S5, "2주~12개월 평균"), (["w2", "m1", "m3", "m6"], "2주~6개월 평균")]:
            rows.append(dict(comparison=f"{a} - {b}", fault=lab, history=hl, design="후반부 평가") | fdiff(cell(H, a, "det_@1", faults, scens), cell(H, b, "det_@1", faults, scens)))
            rows.append(dict(comparison=f"{a} - {b}", fault=lab, history=hl, design="표준") | fdiff(cell(M, a, "det_@1", faults, scens), cell(M, b, "det_@1", faults, scens)))
R = pd.DataFrame(rows); R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", ""); R.to_csv(T / "d8_diffs_all.csv", index=False)
md("d8_diffs_pooled", R[R.history.str.contains("평균") & (R.fault == "derate5")], "검증 분기 후반부 평가와 표준 설계의 차이 비교, 5 % 출력 저감 (폴드 블록 95 % 구간)", index=False)
md("d8_constraints_by_history", R[(R.comparison == "PINN+S - NN+S") & (R.fault == "derate5") & (R.design == "후반부 평가")], "후반부 평가: 물리 제약의 검출 기여, 학습 이력별", index=False)

json.dump(MD, open(OUT / "tables_part2.json", "w"), ensure_ascii=False, indent=1)
open(OUT / "tables_part2.md", "w").write("\n\n".join(f"### {k}\n\n{v}" for k, v in MD.items()))
print("part 2:", len(MD), "tables")
