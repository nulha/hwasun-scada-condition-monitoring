"""One table from the runs of rev1_ret_gp_refit.py, with the subsample chosen in the tuning
run and the test NMAE that the tuning run produced for the same units.
Usage: python -I rev1_ret_gp_refit_merge.py <GP_log.csv of rev1_ret_tune.py> <out.csv> <gp_refit.csv> [<gp_refit.csv> ...]
As run for the paper:
    python -I scripts/rev1_ret_gp_refit_merge.py work/rev1/ret/tune_remote/GP_log.csv work/rev1/ret/gp_refit/gp_refit_all.csv \\
        work/rev1/ret/gp_refit/gp_refit.csv work/rev1/ret/gp_refit_b1/gp_refit.csv"""
import sys
import pandas as pd

lg = pd.read_csv(sys.argv[1]).set_index(["fold", "turbine_id", "scenario"])
g = pd.concat([pd.read_csv(f) for f in sys.argv[3:]], ignore_index=True)
g["chosen_in_tuning"] = [int(lg.at[(r.fold, r.turbine_id, r.scenario), "chosen"]) for r in g.itertuples()]
g["nmae_tuned_run"] = [lg.at[(r.fold, r.turbine_id, r.scenario), "test_nmae"] for r in g.itertuples()]
g["scenario"] = pd.Categorical(g.scenario, ["m12", "full"]); g = g.sort_values(["scenario", "turbine_id"]).reset_index(drop=True); g["scenario"] = g.scenario.astype(str)
g.to_csv(sys.argv[2], index=False)
print(g.round(3).to_string(index=False))
d = g.nmae_refit_5000 - g.nmae_conditioned_5000
print(f"exact refit minus conditioned variant: {len(g)} units, mean {d.mean():.3f}, min {d.min():.3f}, max {d.max():.3f} (points of NMAE)")
