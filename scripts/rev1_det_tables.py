"""Tables of the detection analyses of the revision (D1 to D7) from the outputs of rev1_det_run.py.
Usage: python -I rev1_det_tables.py <v3_dir> <sota_dir> <det_out_dir>
Writes <det_out_dir>/tables/*.csv (the numbers behind every table), tables.json and tables.md (the same tables as Markdown).
"""
import sys, os, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev1_det_stats as ST
V, O, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); T = OUT / "tables"; T.mkdir(exist_ok=True)
SC = ["w2", "m1", "m3", "m6", "m12", "full"]; SN = {"w2": "2주", "m1": "1개월", "m3": "3개월", "m6": "6개월", "m12": "12개월", "full": "24개월", "all": "6개 이력 평균"}
F11 = ["derate3", "derate5", "derate10", "cap95", "cap90", "cap85", "anemo0.3", "anemo0.5", "anemo1.0", "yaw10", "yaw20"]
MODELS = ["IEC", "GBM", "NN", "PINN"]; SCALES = ["B", "S", "C0", "BW", "SI"]
ORDER = [f"{m}+{s}" for m in MODELS for s in SCALES if not (m == "IEC" and s == "SI")]
MD = {}

def md(key, df, title, index=True, nd=3):
    d = df.copy()
    if index: d = d.reset_index()
    fmt = lambda x: "" if (isinstance(x, float) and np.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x))
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "|".join("---" for _ in d.columns) + "|"] + ["| " + " | ".join(fmt(x) for x in r) + " |" for r in d.itertuples(index=False)]
    MD[key] = f"**{title}**\n\n" + "\n".join(lines); df.to_csv(T / f"{key}.csv", index=index)

M = pd.read_csv(OUT / "main_rows.csv"); W = pd.read_pickle(OUT / "main_win.pkl"); WM = {m: g for m, g in W.groupby("method")}
A = pd.read_csv(OUT / "abl_rows.csv"); WA = pd.read_pickle(OUT / "abl_win.pkl"); WAV = {v: g for v, g in WA.groupby("variant")}
RM = {m: g for m, g in M.groupby("method")}; RA = {v: g for v, g in A.groupby("variant")}

# D1: model x scale
def wide(col, faults): return M[M.fault.isin(faults)].pivot_table(index="method", columns="scenario", values=col).reindex(ORDER)[SC].rename(columns=SN)
for key, faults, lab in (("d1_det5", ["derate5"], "5 % 출력 저감"), ("d1_mean11", F11, "11개 결함 평균")):
    md(key, wide("det_@1", faults), f"{lab} 검출률, 전체 터빈-분기 (오경보 1회/1000 h에 맞춘 임계값, 폴드 평균)")
    md(key + "_ne", wide("det_@1x_ne", faults), f"{lab} 검출률, 이벤트 터빈-분기 10개 제외 (임계값도 이들 없이 맞춤)")
allf = M[M.fault.isin(F11)].groupby(["scenario", "method", "fault"])[["det_@1", "det_@1x_ne"]].mean().reset_index(); allf.to_csv(T / "d1_all_faults_long.csv", index=False)
for s in SC:
    x = allf[allf.scenario == s].pivot(index="method", columns="fault", values="det_@1").reindex(ORDER)[F11]
    md(f"d1_faults_{s}", x, f"결함별 검출률, 학습 이력 {SN[s]} (전체 터빈-분기)", nd=2)
    x = allf[allf.scenario == s].pivot(index="method", columns="fault", values="det_@1x_ne").reindex(ORDER)[F11]
    md(f"d1_faults_{s}_ne", x, f"결함별 검출률, 학습 이력 {SN[s]} (이벤트 터빈-분기 제외)", nd=2)
md("d1_faults_pooled", M[M.fault.isin(F11)].pivot_table(index="method", columns="fault", values="det_@1").reindex(ORDER)[F11], "결함별 검출률, 6개 이력 평균 (전체 터빈-분기)", nd=2)

# D6: paired differences with block resampling
def cmp(ra, rb, wa, wb, faults, scens, ne=False):
    col, hit = ("det_@1x_ne", "hit_@1x") if ne else ("det_@1", "hit_@1")
    a = ra[ra.fault.isin(faults) & ra.scenario.isin(scens)].groupby(["fold", "scenario"])[col].mean(); b = rb[rb.fault.isin(faults) & rb.scenario.isin(scens)].groupby(["fold", "scenario"])[col].mean()
    d = (a - b).dropna(); df = d.groupby("fold").mean(); m, lo, hi, pb = ST.fold_ci(df); alo, ahi = ST.adj_ci(df)
    out = dict(a=a.reindex(d.index).mean(), b=b.reindex(d.index).mean(), delta=m, lo=lo, hi=hi, adj_lo=alo, adj_hi=ahi)
    if wa is not None:
        if ne: wa, wb = wa[wa["ne"]], wb[wb["ne"]]
        _, tlo, thi = ST.turb_ci(wa, wb, faults, scens, hit); out |= dict(turb_lo=tlo, turb_hi=thi)
    return out | dict(p_t=ST.ttest(df), p_sign=ST.signflip(df), p_boot=pb, folds_pos=int((df > 0).sum()), folds=len(df))

def family(rows, key, title, holm_mask=None):
    R = pd.DataFrame(rows); mask = np.ones(len(R), bool) if holm_mask is None else np.asarray(holm_mask)
    R["holm_row"] = np.nan; R["holm_table"] = np.nan; R.loc[mask, "holm_table"] = ST.holm(R.loc[mask, "p_t"])      # Holm on the paired t-test: within the six histories of a comparison, and over the table
    for _, ix in R[mask].groupby([c for c in ("comparison", "fault") if c in R.columns], sort=False).groups.items(): R.loc[ix, "holm_row"] = ST.holm(R.loc[ix, "p_t"])
    R["sig95"] = np.where((R.lo > 0) | (R.hi < 0), "*", "")
    R["sig_all"] = np.where(((R.lo > 0) | (R.hi < 0)) & ((R.adj_lo > 0) | (R.adj_hi < 0)) & (R.get("turb_lo", R.lo).fillna(R.lo) * R.get("turb_hi", R.hi).fillna(R.hi) > 0), "*", "")
    R["holm05"] = np.where(R.holm_table < .05, "*", ""); md(key, R, title, index=False); return R

def grid(pairs, faults, key, title, ne=False, pooled=True):
    rows = []
    for lab, a, b in pairs:
        for s in SC + (["all"] if pooled else []):
            rows.append(dict(comparison=lab, history=SN[s]) | cmp(RM[a], RM[b], WM[a], WM[b], faults, SC if s == "all" else [s], ne))
    R = pd.DataFrame(rows); return family(rows, key, title, (R.history != SN["all"]).to_numpy())

D5F = ["derate5"]
con = grid([("PINN+S - NN+S", "PINN+S", "NN+S"), ("PINN+B - NN+B", "PINN+B", "NN+B"), ("PINN+BW - NN+BW", "PINN+BW", "NN+BW"), ("PINN+C0 - NN+C0", "PINN+C0", "NN+C0")], D5F, "d6_constraints",
           "물리 제약의 검출 기여 (같은 스케일에서 PINN - NN), 5 % 출력 저감")
grid([("PINN+S - NN+S", "PINN+S", "NN+S"), ("PINN+B - NN+B", "PINN+B", "NN+B")], D5F, "d6_constraints_ne", "물리 제약의 검출 기여, 이벤트 터빈-분기 제외", ne=True)
grid([("PINN+S - NN+S", "PINN+S", "NN+S"), ("PINN+B - NN+B", "PINN+B", "NN+B")], F11, "d6_constraints_mean11", "물리 제약의 검출 기여, 11개 결함 평균")
# pooled over the short and the long histories (fold blocks)
rows = [dict(comparison="PINN+S - NN+S", histories=lab) | cmp(RM["PINN+S"], RM["NN+S"], WM["PINN+S"], WM["NN+S"], D5F, sc) for lab, sc in
        (("2주~6개월", ["w2", "m1", "m3", "m6"]), ("12, 24개월", ["m12", "full"]), ("6개 이력", SC))]
family(rows, "d6_constraints_pooled", "물리 제약의 검출 기여, 이력을 묶은 평균 (5 % 출력 저감)", np.zeros(len(rows), bool))
grid([(f"{m}+S - {m}+B", f"{m}+S", f"{m}+B") for m in MODELS], D5F, "d6_scale_S_vs_B", "기울기 기반 스케일의 기여 (같은 모델에서 S - B), 5 % 출력 저감")
grid([(f"{m}+S - {m}+B", f"{m}+S", f"{m}+B") for m in MODELS], D5F, "d6_scale_S_vs_B_ne", "기울기 기반 스케일의 기여, 이벤트 터빈-분기 제외", ne=True)
grid([(f"{m}+S - {m}+B", f"{m}+S", f"{m}+B") for m in MODELS], F11, "d6_scale_S_vs_B_mean11", "기울기 기반 스케일의 기여, 11개 결함 평균")
ctl = [(f"{m}+{c} - {m}+S", f"{m}+{c}", f"{m}+S") for m in MODELS for c in ("C0", "BW", "SI") if f"{m}+{c}" in RM]
grid(ctl, D5F, "d6_controls_vs_S", "재가중 대조군 - 기울기 기반 스케일 (같은 모델), 5 % 출력 저감")
grid(ctl, D5F, "d6_controls_vs_S_ne", "재가중 대조군 - 기울기 기반 스케일, 이벤트 터빈-분기 제외", ne=True)
grid(ctl, F11, "d6_controls_vs_S_mean11", "재가중 대조군 - 기울기 기반 스케일, 11개 결함 평균")
grid([(f"{m}+{c} - {m}+B", f"{m}+{c}", f"{m}+B") for m in MODELS for c in ("C0", "BW")], D5F, "d6_controls_vs_B", "재가중 대조군 - 구간 기반 스케일 (같은 모델), 5 % 출력 저감")
grid([(f"PINN+S - {x}", "PINN+S", x) for x in ORDER if x != "PINN+S"], D5F, "d6_proposed_vs_grid", "제안 조합(PINN+S) - 다른 모델·스케일 조합, 5 % 출력 저감")
grid([(f"PINN+S - {x}", "PINN+S", x) for x in ORDER if x != "PINN+S"], D5F, "d6_proposed_vs_grid_ne", "제안 조합(PINN+S) - 다른 조합, 이벤트 터빈-분기 제외", ne=True)

# detection table: proposed combination against every benchmark method (fold values of det_sota_r1.csv)
DS = pd.read_csv(O / "det_sota_r1.csv"); names = [m for m in DS.method.unique() if m not in ("PINN", "PINN-curv", "PINN-bin", "PINN-turb", "PINN-bin-w", "PINN-turb-w")]
for key, faults, lab in (("d6_table2_det5", ["derate5"], "5 % 출력 저감"), ("d6_table2_mean11", F11, "11개 결함 평균")):
    rows = []; x = DS[DS.fault.isin(faults)].groupby(["fold", "scenario", "method"]).det1.mean().unstack("method")
    for m in names:
        for s in SC:
            d = (x["PINN"] - x[m]).xs(s, level="scenario").dropna(); mm, lo, hi, pb = ST.fold_ci(d); alo, ahi = ST.adj_ci(d)
            rows.append(dict(comparison=f"PINN+S - {m}", history=SN[s], a=x["PINN"].xs(s, level="scenario").mean(), b=x[m].xs(s, level="scenario").mean(), delta=mm, lo=lo, hi=hi, adj_lo=alo, adj_hi=ahi,
                             p_t=ST.ttest(d), p_sign=ST.signflip(d), p_boot=pb, folds_pos=int((d > 0).sum()), folds=len(d)))
    R = family(rows, key, f"원고 표 2의 비교 전체 (제안 조합 - 각 방법), {lab}: 폴드 블록, 인접 폴드 블록, Holm 보정")
    summ = pd.DataFrame([dict(panel=lab, comparisons=len(R), star_fold_block=int((R.sig95 == "*").sum()), star_adjacent_blocks=int((((R.adj_lo > 0) | (R.adj_hi < 0))).sum()), star_holm_table=int((R.holm_table < .05).sum()), star_holm_row=int((R.holm_row < .05).sum()),
                              star_holm_signflip=int((ST.holm(R.p_sign) < .05).sum()), smallest_p_t=R.p_t.min(), smallest_p_sign=R.p_sign.min())]); md(key + "_summary", summ, f"표 2의 별표 개수, {lab}", index=False)

# component ablation of the proposed combination
def abl_grid(faults_list, scen_sets, key, title):
    rows = []
    for va, vb in (("cross+EWMA", "cross+INST"), ("cross+EWMA", "own+EWMA"), ("cross+CUSUM", "cross+EWMA"), ("cross+EWMA", "own+INST")):
        for fl in faults_list:
            for lab, sc in scen_sets: rows.append(dict(comparison=f"{va} - {vb}", fault=fl if isinstance(fl, str) else "mean11", history=lab) | cmp(RA[va], RA[vb], WAV[va], WAV[vb], [fl] if isinstance(fl, str) else fl, sc))
    return family(rows, key, title)
abl_grid(["derate3", "derate5", "derate10", F11], [(SN["all"], SC)], "d6_components_pooled", "구성요소 기여 (제안 조합의 점수·누적 방식), 6개 이력 평균")
abl_grid(["derate5"], [(SN[s], [s]) for s in SC], "d6_components_by_history", "구성요소 기여, 이력별 (5 % 출력 저감)")
rows = []
for va, vb in (("cross+EWMA", "cross+INST"), ("cross+EWMA", "own+EWMA")):
    rows.append(dict(comparison=f"{va} - {vb}", fault="derate5", history=SN["all"]) | cmp(RA[va], RA[vb], WAV[va], WAV[vb], ["derate5"], SC, ne=True))
family(rows, "d6_components_pooled_ne", "구성요소 기여, 이벤트 터빈-분기 제외 (5 % 출력 저감, 6개 이력 평균)")

# D7: power cap at 90 %
c = pd.concat([RM["NN+B"][RM["NN+B"].fault == "cap90"].assign(row="NN+B, 터빈 간 점수 + EWMA"), RA["cross+EWMA"][RA["cross+EWMA"].fault == "cap90"].assign(row="PINN+S, 터빈 간 점수 + EWMA (제안)"),
               RA["cross+INST"][RA["cross+INST"].fault == "cap90"].assign(row="PINN+S, 터빈 간 점수, 누적 없음"), RA["own+EWMA"][RA["own+EWMA"].fault == "cap90"].assign(row="PINN+S, 단일 터빈 + EWMA")])
x = c.pivot_table(index="row", columns="scenario", values="det_@1")[SC]; x["all"] = x.mean(1); md("d7_cap90", x.rename(columns=SN), "정격의 90 % 출력 제한의 검출률 (오경보 1회/1000 h)")

json.dump(MD, open(OUT / "tables_part1.json", "w"), ensure_ascii=False); (OUT / "tables_part1.md").write_text("\n\n".join(f"<!-- {k} -->\n{v}" for k, v in MD.items()) + "\n"); print("part 1:", len(MD), "tables")
