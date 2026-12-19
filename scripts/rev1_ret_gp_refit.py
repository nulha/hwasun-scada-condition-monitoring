"""What the shortcut of the GP tuning costs. For a few units the Gaussian process with a
5000-hour subsample is fitted in three ways: (a) default of the submitted runs (2000 hours), (b) kernel hyperparameters of (a), conditioned
on 5000 hours (the shortcut of rev1_ret_tune.py), (c) hyperparameters estimated anew on the 5000 hours (exact refit).
Usage: python -I rev1_ret_gp_refit.py <work_dir> <out_dir> <n_proc> <fold> <scenarios, comma-separated> <turbines, comma-separated>
Writes <out_dir>/gp_refit.csv (test NMAE of the three fits per unit, with the stored value of the submitted run for (a))."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time, warnings
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv; W, OUT, NPROC, FOLD = Path(argv[1]), Path(argv[2]), int(argv[3]), int(argv[4]); SCEN = argv[5].split(","); TUR = [int(x) for x in argv[6].split(",")]
sys.argv = [argv[0], argv[1], str(OUT), argv[3], "GP"]
import pirm_lib as L, run_v3 as V3, run_sota as RS, rev1_ret_tune as TU
sys.argv = argv; assert "rev1/ret" in str(OUT.resolve())

def job(a):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    t, s = a; d = V3.DATA[(FOLD, t)]; tr, va = V3.subset(d, s); full = pd.concat([tr, va]); ev = d[d.split.isin(["validation", "test"])]; em = V3.eval_mask(ev, s); y = ev.power_kw.to_numpy()
    nm = lambda f: float(np.abs(y[em] - f(ev)[em]).mean() / L.R * 100); t0 = time.time(); m, X = TU.gp_fit(full); a_ = nm(TU.gp_pred(m, X)); ta = time.time() - t0
    t0 = time.time(); b_ = nm(TU.gp_pred(TU.gp_cond(m, X, full, 5000), X)); tb = time.time() - t0; sub = full.sample(min(5000, len(full)), random_state=0)
    k = ConstantKernel(1., (1e-2, 1e2)) * RBF(np.full(7, 2.), (1e-1, 1e3)) + WhiteKernel(.05, (1e-5, 1.)); t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); mc = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(X(sub), sub.power_kw.to_numpy() / L.R)
    c_ = nm(TU.gp_pred(mc, X))
    return dict(fold=FOLD, turbine_id=t, scenario=s, n_train=len(full), n_fit_large=len(sub), nmae_default_2000=a_, nmae_conditioned_5000=b_, nmae_refit_5000=c_, secs_default=ta, secs_conditioned=tb, secs_refit=time.time() - t0)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); jobs = [(t, s) for s in SCEN for t in TUR]
    with Pool(min(NPROC, len(jobs)), initializer=V3.init) as pool: R = pd.DataFrame(pool.map(job, jobs, chunksize=1))
    st = pd.read_csv(W / "sota/sota_log.csv").query("config == 'GP'").set_index(["fold", "turbine_id", "scenario"]).test_nmae
    R["nmae_stored_default"] = [st.get((r.fold, r.turbine_id, r.scenario), np.nan) for r in R.itertuples()]; R.to_csv(OUT / "gp_refit.csv", index=False); pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
    print("mean:", R[["nmae_default_2000", "nmae_conditioned_5000", "nmae_refit_5000"]].mean().round(3).to_dict(), "| default against stored, largest difference:", float((R.nmae_default_2000 - R.nmae_stored_default).abs().max()))
