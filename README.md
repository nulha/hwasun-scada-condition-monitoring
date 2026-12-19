# Physical constraints and cross-turbine consistency in SCADA-based condition monitoring of wind turbines: analysis code and processed results

This repository contains the analysis code and the processed result files of the paper

> H. Jang, S. Jeong, G. Song, W. Joo and C. Kang, "Quantifying the Benefit of Physical Constraints and Cross-Turbine Consistency in
> SCADA-Based Condition Monitoring of Wind Turbines", submitted to *Machines* (MDPI), 2026.

The study uses hourly SCADA data (nacelle wind speed and active power) of the eight 2 MW turbines of the Hwasun wind farm, Republic of
Korea, and public day-ahead weather forecasts, April 2021 to December 2025. It quantifies, over ten rolling folds, how physical
constraints of the normal power model, the residual scale, the comparison between turbines and the accumulation over time contribute
to prediction accuracy and to the detection of injected faults.

The raw data are public but are not redistributed here. The section [Data](#data-not-included) says where to obtain them, and
[Execution order](#execution-order) lists every step from the raw files to the tables and figures. The result files that the tables
are made from are included, so the tables can be regenerated without the raw data ([Quick check](#quick-check-without-the-raw-data)).

Archived release: https://doi.org/10.5281/zenodo.25405289 (version 1.0.0). Repository: https://github.com/nulha/hwasun-scada-condition-monitoring

## Contents

```
scripts/                 analysis code (Python, a few shell scripts that record the order of long runs)
  prepare_data.py        raw files -> merged analysis set, rolling folds, rule-based labels (Table A1)
  pirm_lib.py            normal power models, physical constraints, residual scales, cross-turbine score, control charts
  run_*.py               training: constrained and unconstrained networks, benchmark methods, contaminated-baseline experiment
  eval_*.py, case_*.py   accuracy, fault injection and detection, calibration, field case study
  rev1_acc_*.py          revision: accuracy, units, constraint weight, density elasticity, field events, station observations
  rev1_det_*.py          revision: model-by-scale grid, false alarm targets, ramps, chart settings, thresholds, statistics
  rev1_ret_*.py/.sh      revision: labeling rules and label variants, tuned benchmark methods, seeds, constraint settings
  rev1_win_*.py/.sh      revision: anemometer faults injected into the wind-speed input
  rev1_s1_holm.py        Holm adjustment for the accuracy (48 comparisons) and detection (96 comparisons) tables
  make_*.py, rev1_paper_sup_*.py, rev1_fig2.py     table rows and figures
results/reanalysis_A/    exclusion lists of the unit rules (drop_r1.txt is the rule of the paper) and the evaluation run script
work/                    processed result files (CSV); the pipeline writes its large intermediate files here as well (not tracked)
docs/GLOSSARY.md         English meaning of the Korean labels that occur in some result files
```

Processed results in `work/` (647 files, 116 MB), for example:

| File | Content |
|---|---|
| `work/v3/v3_log.csv`, `work/sota/sota_log.csv` | one row per trained model (fold, turbine, training history, configuration): hours used, test NMAE of every seed |
| `work/v3/acc_v3_r1.csv`, `work/sota/sota_acc_r1.csv`, `work/rev1/acc/a1_lofo_byfold_exact.csv` | pooled and fold-level accuracy |
| `work/sota/det_sota_r1.csv`, `work/rev1/win/det/main_rows.csv` | detection rate and realized false alarm rate per fold, history, method and fault setting |
| `work/rev1/win/det/tables/*.csv` | the numbers behind every detection table, with intervals and p-values |
| `work/paper/case_v3_episodes.csv`, `case_events.csv`, `case_preq_events.csv` | alarm episodes and sustained events of the field case study |
| `work/label_rules/fold_XX/cleaning_rules_train_history.json` | thresholds of the labeling rules fitted for every fold |
| `work/rev1/ret/` | label variants, tuned benchmark methods, single seeds, constraint settings |

Hourly files (analysis set, predictions, window-level detection outcomes, station observations) are not included; the pipeline
recreates them.

## Requirements

Python 3.12 and the packages of `requirements.txt` (NumPy, pandas, SciPy, scikit-learn, PyTorch, Matplotlib). All runs used the CPU
build of PyTorch on one desktop computer with 16 threads; no GPU is needed. Data preparation takes seconds and the tables minutes;
training, tuning and the detection runs take hours each.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from the root of the repository. `-I` (isolated mode) is how the scripts were run; it can be omitted.

## Data (not included)

**1. SCADA record.** Korea Western Power Co., Ltd., "Hwasun Wind Power Plant SCADA Generation Information (AI-friendly)", Public Data
Portal of the Republic of Korea, dataset 15159036, file of 31 December 2025: <https://www.data.go.kr/data/15159036/fileData.do>.
The CSV is read as published (encoding cp949). Columns used: `일자(1시간단위)` (date and hour), `발전호기` (turbine number, 1 to 8),
`나셀 풍속(초당 미터)` (nacelle wind speed, m/s) and `계통 유효 전력(킬로와트)` (active power, kW).

**2. GFS forecasts.** Global Forecast System of NOAA: <https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast>.
Needed: the run initialized at 00 UTC of the previous day, forecast hours 15 to 39, at the grid point of the farm (35.09° N,
127.06° E), as one CSV with one row per run and forecast hour and the columns

```
run_utc, lead_h, valid_kst,
u10_ms, v10_ms, u50_ms, v50_ms, u80_ms, v80_ms, u100_ms, v100_ms,
temperature_2m_k, temperature_80m_k, temperature_100m_k, relative_humidity_2m_pct,
surface_pressure_pa, pressure_msl_pa, pbl_height_m,
sfc_heat_flux_wm2, latent_heat_flux_wm2, u_momentum_flux_nm2, v_momentum_flux_nm2, orography_m, land_mask
```

**3. LDAPS forecasts.** Local Data Assimilation and Prediction System of the Korea Meteorological Administration, Open MET Data
Portal: <https://data.kma.go.kr/data/rmt/rmtList.do?code=340&pgmNo=65>. Needed: the run initialized at 00 UTC of the previous day,
forecast hours 15 to 39 (38 where 39 is not issued), at the grid cell of the farm, as one CSV with the columns

```
run_utc, lead_h, valid_kst, u10_ms, v10_ms, u50_min_ms, v50_min_ms, temperature_2m_k, relative_humidity_2m_pct, surface_pressure_pa
```

and a second CSV with the same columns for the four neighboring cells and a column `grid_direction` (`east`, `west`, `south`, `north`).

`valid_kst` is the valid time in Korean Standard Time; a file may repeat the rows of the grid point once per turbine (column
`turbine_id`), in which case they are collapsed. `prepare_data.py` forms hourly interval means from consecutive forecast hours,
interpolates to hub height, computes the dry-air density at hub height and the five context variables, and aligns them with the
SCADA hours. The programs that extract the point series from the model files are not part of this repository; any extraction that
yields the columns above can be used.

**4. Station observations** (Appendix E of the paper only). Synoptic reports of the stations Gwangju (WMO 47156) and Suncheon (47174):

```
# NOAA Integrated Surface Database, global-hourly files in the public NOAA bucket (the records of the two stations end on 24 August 2025)
mkdir -p work/rev1/obs/raw
for y in 2021 2022 2023 2024 2025; do for s in 47156099999 47174099999; do
  curl -f -o work/rev1/obs/raw/${s}_${y}.csv https://noaa-global-hourly-pds.s3.amazonaws.com/$y/$s.csv; done; done
# OGIMET archive for August to December 2025 (one request per station and month, with pauses)
python -I scripts/rev1_acc_a8_fetch.py work/rev1/obs/raw_ogimet
```

The database is described at <https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database>. The ten files
downloaded with the commands above on 19 December 2026 were identical to the files used for the paper.

## Quick check without the raw data

The following commands read only the result files of this repository and write the table rows to `paper/` (LaTeX rows) and the
figures to `paper/rev1/`:

```
python -I scripts/make_main_tables.py                         # Tables 2, 3 and 4
TAG=_r1 SENS=_r0,_r3 python -I scripts/make_sota_tables.py work/sota work/paper/case_events.csv paper/tables    # Table 5 (preq_main.tex)
python -I scripts/rev1_paper_sup_acc.py                       # rows of the appendix tables on labels, units, accuracy and field events
python -I scripts/rev1_paper_sup_det.py                       # rows of the appendix tables on detection, Figure A1
python -I scripts/rev1_fig2.py . paper/rev1                   # Figure 2
python -I scripts/rev1_win_tables.py work/rev1/win/det        # anemometer faults in the input against the power-side construction
```

## Execution order

`N` is the number of worker processes (15 in our runs).

**Step 0. Data preparation and labels (Appendix A).**

```
python -I scripts/prepare_data.py --scada <SCADA csv> --gfs <GFS csv> --ldaps <LDAPS csv> --ldaps-neighbors <neighbor csv> --out work
python -I scripts/rev1_ret_labels_verify.py work work/label_rules work/rev1/ret/labels    # rules re-implemented from the text of Table A1
python -I scripts/rev1_ret_labels_doc.py    work work/label_rules work/rev1/ret/labels
```

`work/slim.pkl` (1,733,104 rows: ten folds of 24 months of training, 3 of validation and 3 of testing, eight turbines) is the input
of every later step. Labels: `CUTIN_ANOMALY` = Type 1, `CURTAILMENT` = Type 2, `ABNORMAL_DATA` = Type 3, `NORMAL`. The rules are
fitted for every fold on the SCADA history up to the end of its training window.

**Step 1. Training.**

```
python -I scripts/run_v3.py   work work/v3   N       # IEC curve, unconstrained and constrained networks (five seeds), envelope hold-out
python -I scripts/run_sota.py work work/sota N       # GP, gradient boosting, deep ensemble, LSTM, autoencoder
python -I scripts/run_contam_v3.py work work/v3 N    # fault present during training
```

Adding `smoke` as a fourth argument to `run_v3.py` or `run_sota.py` trains two units only (about one minute).

**Step 2. Evaluation of the first version** (accuracy, fault injection, calibration, field case study).

```
python -I scripts/eval_v3_acc.py work work/v3                          # selection of the constraint weight without an exclusion rule
python -I scripts/rev1_ret_droplist.py work work/v3                    # prints the exclusion list of rule R1 (= results/reanalysis_A/drop_r1.txt)
bash results/reanalysis_A/run_all.sh results/reanalysis_A              # accuracy and detection under the unit rules r0 to r4
TAG=_r1 python -I scripts/eval_v3_det_summary.py work/v3
python -I scripts/eval_sota_scale.py work work/v3 work/sota
python -I scripts/eval_contam_v3.py work work/v3
python -I scripts/eval_cross_corr.py work work/v3
python -I scripts/case_v3.py work work/v3 work/paper                   # field case study: alarms on all operating test hours
python -I scripts/case_events.py work/paper paper/tables
python -I scripts/case_preq.py work/paper work/sota paper/tables
python -I scripts/unit_ophours.py work
```

Rule R1 (`_r1`) leaves out the units that have no normal operating hour in their training window; it is the rule of the paper. The
variable `EVQ` in the run scripts lists the ten turbine-quarters with a sustained field event (fold:turbine).

**Step 3. Revision: accuracy, units, density, field events (Appendices B, C, E, F).**

```
for s in a1_gap a1_lofo a2_stats a3_units a4_beta a5_elasticity a6_field a7_sector; do python -I scripts/rev1_acc_$s.py; done
python -I scripts/rev1_acc_a8_obs.py work/rev1/obs/raw work/rev1/obs/raw_ogimet
python -I scripts/rev1_acc_a9_obs.py work/rev1/obs/raw work/rev1/obs/raw_ogimet <scratch dir>
python -I scripts/rev1_acc_a10_model_elasticity.py work work/rev1/acc N
python -I scripts/rev1_acc_a10_regime_shares.py
```

**Step 4. Revision: labels, tuned benchmark methods, seeds, constraint settings.**

```
python -I scripts/rev1_ret_relabel.py work work/rev1/ret/labels          # label variants L- (lenient) and L+ (strict)
mkdir -p work/rev1/ret/tune work/rev1/ret/logs
python -I scripts/rev1_ret_tune.py work work/rev1/ret/tune N GBM ""       # tuning of gradient boosting
bash scripts/rev1_ret_run_tune_a.sh                                       # tuning of the network and the deep ensemble
bash scripts/rev1_ret_chain.sh                                            # tuned GBM/NN/DE, label variants, tuning of LSTM and GP, seeds, constraint settings
bash scripts/rev1_ret_stage_b_eval.sh                                     # all tuned methods: merge, checks, detection, tables
python -I scripts/rev1_ret_tab_labels.py work work/rev1/ret/labels Lminus=work/rev1/ret/labels/Lminus Lplus=work/rev1/ret/labels/Lplus
python -I scripts/rev1_ret_tab_labelshare.py work work/rev1/ret/labels
python -I scripts/rev1_ret_tuned_lofo.py
python -I scripts/rev1_ret_gp_refit.py work work/rev1/ret/gp_refit    4 1 full     1,2,3,4
python -I scripts/rev1_ret_gp_refit.py work work/rev1/ret/gp_refit_b1 8 1 full,m12 5,6,7,8
python -I scripts/rev1_ret_gp_refit_merge.py work/rev1/ret/tune_remote/GP_log.csv work/rev1/ret/gp_refit/gp_refit_all.csv \
    work/rev1/ret/gp_refit/gp_refit.csv work/rev1/ret/gp_refit_b1/gp_refit.csv
```

In our runs the LSTM and the Gaussian process were tuned with the same script (`rev1_ret_tune.py`) on a second computer; their
results are kept in `work/rev1/ret/tune_remote/`, which `rev1_ret_stage_b_eval.sh` and `rev1_ret_tuned_lofo.py` read. When all
methods are tuned on one computer, as `rev1_ret_chain.sh` does, the files `LSTM_*` and `GP_*` are written to `work/rev1/ret/tune/`
and have to be copied to `work/rev1/ret/tune_remote/` for `rev1_ret_tuned_lofo.py`. `rev1_ret_run_tune.sh` tunes the five methods
one after the other and can be used instead of the second and third command.

**Step 5. Revision: detection (Appendix D).** Package DET injects the anemometer faults on the power side (`work/rev1/det`); item D11
repeats every run with these faults injected into the wind-speed input (`work/rev1/win/det`), which is what the paper reports.

```
for job in main charts preqx half; do python -I scripts/rev1_det_run.py work work/v3 work/sota N work/rev1/det $job; done
python -I scripts/rev1_det_check.py work/v3 work/sota work/rev1/det       # reproduces the detection rates of the first version
python -I scripts/rev1_det_d9.py  work work/v3 work/sota 2 work/rev1/det run
python -I scripts/rev1_det_d10.py work work/v3 work/sota N work/rev1/det
python -I scripts/rev1_win_preds.py work work/rev1/win N                  # refits NN, selected constrained model and GBM; predictions at changed wind speeds
bash scripts/rev1_win_run_all.sh                                          # jobs main, d9, d10, att, charts, half, compare
for d in work/rev1/det work/rev1/win/det; do
  python -I scripts/rev1_det_tables.py  work/v3 work/sota $d
  python -I scripts/rev1_det_tables2.py $d
  python -I scripts/rev1_det_d9.py work work/v3 work/sota 2 $d tables
done
python -I scripts/rev1_det_d10_exact.py work/rev1/win/det work/rev1/det
python -I scripts/rev1_win_tables.py work/rev1/win/det
python -I scripts/rev1_s1_holm.py work/rev1/win/det/tables
```

**Step 6. Tables and figures.**

```
TAG=_r1 python -I scripts/make_paper_tables.py work/v3 paper/tables
TAG=_r1 SENS=_r0,_r3 python -I scripts/make_sota_tables.py work/sota work/paper/case_events.csv paper/tables
python -I scripts/make_short_tables.py paper/tables
python -I scripts/make_main_tables.py
python -I scripts/rev1_paper_sup_acc.py
python -I scripts/rev1_paper_sup_det.py
python -I scripts/make_paper_figs.py work paper/figures 1 9              # Figure 1 (fig01_framework) and Figure 3 (fig09_case)
python -I scripts/rev1_fig2.py . paper/rev1                               # Figure 2
```

## Where the tables and figures come from

| Paper | Script | Result files |
|---|---|---|
| Table 2 (accuracy) | `eval_sota_acc.py`, `rev1_acc_a2_stats.py`, `rev1_s1_holm.py`, `make_main_tables.py` | `work/rev1/acc/a2_table1_reproduced.csv`, `a2_paired_vs_pinn.csv`, `work/rev1/s1/s1_acc_cells.csv` |
| Table 3 (detection of a 5% derating) | `eval_sota_det.py`, `rev1_win_run.py`, `rev1_det_tables.py`, `rev1_s1_holm.py`, `make_main_tables.py` | `work/rev1/win/det/tables/d6_table2_det5.csv`, `d1_det5.csv`, `work/rev1/s1/s1_det_cells.csv` |
| Table 4 (model by scale) | `rev1_win_run.py`, `rev1_det_d9.py`, `make_main_tables.py` | `tables/d1_det5.csv`, `d1_mean11.csv`, `d9_det_preq_derate5.csv`, `d9_det_preq_mean11.csv` |
| Table 5 (deployable thresholds) | `eval_sota_det.py`, `make_sota_tables.py` | `work/sota/preq_sota_r1.csv`, `preq_sota_units_r1.csv` |
| Figure 1, Figure 3 | `make_paper_figs.py` (1, 9) | `work/paper/case_v3_hourly.pkl` (pipeline) |
| Figure 2 | `rev1_fig2.py` | `tables/d1_det5.csv`, `d1_faults_*.csv` |
| Section 3.4 (components) | `rev1_det_tables.py` | `tables/d6_components_pooled.csv`, `d6_constraints*.csv`, `d6_scale_S_vs_B.csv` |
| Section 3.5 (field case) | `case_v3.py`, `case_events.py`, `case_preq.py`, `rev1_acc_a6_field.py` | `work/paper/*.csv`, `work/rev1/acc/a6_*.csv` |
| Appendix A, Table A1 (labels) | `prepare_data.py`, `rev1_ret_labels_verify.py`, `rev1_ret_relabel.py`, `rev1_ret_tab_labels.py` | `work/label_rules/`, `work/rev1/ret/labels/*.csv` |
| Appendix B, Tables A2 to A4 (units) | `rev1_acc_a3_units.py`, `unit_ophours.py` | `work/rev1/acc/a3_*.csv` |
| Appendix C, Tables A5 to A7 | `rev1_acc_a4_beta.py`, `rev1_acc_a1_gap.py`, `rev1_acc_a1_lofo.py`, `rev1_ret_tune.py`, `rev1_ret_tab_tuned.py`, `rev1_ret_tuned_lofo.py`, `rev1_ret_r5.py` | `work/rev1/acc/a4_*.csv`, `a1_*.csv`, `work/rev1/ret/tune/tables/*.csv`, `work/rev1/ret/r5/*.csv` |
| Appendix D, Tables A8 to A13, Figure A1 | `rev1_det_run.py`, `rev1_win_run.py`, `rev1_det_tables.py`, `rev1_det_tables2.py`, `rev1_det_d9.py`, `rev1_det_d10.py`, `rev1_paper_sup_det.py` | `work/rev1/win/det/tables/*.csv`, `d10_*_exact.csv`, `work/rev1/ret/seed/*.csv` |
| Appendix E, Table A14 (stations) | `rev1_acc_a8_obs.py`, `rev1_acc_a9_obs.py` | `work/rev1/acc/a8x_*.csv`, `a9_*.csv` |
| Appendix F, Table A15 (density elasticity) | `rev1_acc_a5_elasticity.py`, `rev1_acc_a10_model_elasticity.py`, `rev1_acc_a10_regime_shares.py` | `work/rev1/acc/a5_*.csv`, `a10_*.csv` |

Tables A3, A4, A9, A14 and A15 are formatted from the listed result files when the manuscript is built; the other tables take their
rows from the LaTeX row files written by the scripts above.

## Names used in the code and in the result files

| Name | Meaning |
|---|---|
| `w2`, `m1`, `m3`, `m6`, `m12`, `full` | training history: last two weeks, 1, 3, 6, 12 months, or all 24 months of the training window |
| `lowwind`, `summer` | training restricted to low wind speeds, or to the summer months |
| unit | one turbine in one fold for one training history |
| `M1` / `IEC` | binned power curve with density normalization |
| `NN`, `PINNspec(b=...)`, `PINN-sel`, `PINN` | unconstrained network; constrained network with constraint weight b; constrained network with the weight selected by the envelope hold-out |
| `GP`, `GBM`, `DE`, `LSTM`, `AE`, `IF` | Gaussian process, gradient boosting, deep ensemble, LSTM, autoencoder, isolation forest |
| scale `B` / `binned`, `S` / `physics` / `slope` | residual scale per wind-speed bin; slope-based scale of Equation (4) |
| scale `C0`, `BW`, `SI` | one constant scale per turbine; binned scale weighted by predicted power; Equation (4) with the slope of the IEC curve |
| `derate*`, `cap*`, `anemo*`, `yaw*`, `ramp*` | injected fault settings |
| `_r0` ... `_r4` | unit exclusion rule of an evaluation; `_r1` is the rule of the paper |
| `preq`, `cal`, `matched` | prequential threshold, threshold of the validation quarter, threshold matched in the test quarter |

Some result files of `work/rev1/det/tables` and `work/rev1/win/det/tables` carry Korean labels (for example `2주` = two weeks,
`6개 이력` = six histories); `docs/GLOSSARY.md` lists all of them.

Labels such as A5, D9 or D11 in file names (`rev1_acc_a5_elasticity.py`, `d9_*.csv`), comments and messages number the analyses of the
revision; they are not table numbers. The label `submitted` and file names with `table1` or `table2` refer to the first version of the
manuscript, whose accuracy table and detection table are Tables 2 and 3 of the paper. Messages that name a "Section S-..." refer to
the appendices of the paper.

The functions of `prepare_data.py` between the two marker lines are shared with our study on day-ahead forecasting (Jeong et al.,
"Physics-Constrained Joint Learning of NWP Wind-Speed Correction and Power Curve for Day-Ahead Wind Power Forecasting", submitted);
the forecasting models of that study are not part of this repository.

## Reproducibility checks made for this release

From a copy of this repository and the raw files: `prepare_data.py` reproduced the analysis set of the paper exactly (same rows,
order, labels and values); the smoke runs of `run_v3.py` and `run_sota.py` (108 training jobs) reproduced the stored predictions
with a largest difference of 0.0 kW; 32 evaluation, statistics, table and figure steps (among them `eval_v3_acc.py`,
`eval_sota_acc.py`, `rev1_acc_a1_lofo.py` to `a9`, `rev1_det_tables.py`, `rev1_det_tables2.py`, `rev1_s1_holm.py`,
`rev1_ret_labels_verify.py`, `rev1_ret_relabel.py`, `case_events.py`, `case_preq.py`) reproduced the result files of `work/` byte for
byte; `make_main_tables.py` reproduced the rows of Tables 2 to 4 of the manuscript.
The long training, tuning and detection runs were not repeated for the release; their code is unchanged apart from path names and comments.

## License and citation

The code and the result files are released under the MIT License (see `LICENSE`). If you use them, please cite the paper (see
`CITATION.cff`). The raw data remain subject to the terms of their providers.
