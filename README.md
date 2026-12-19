# SCADA-Based Wind Turbine Condition Monitoring

Analysis code and processed results for *Quantifying the Benefit of Physical Constraints and Cross-Turbine Consistency in SCADA-Based Condition Monitoring of Wind Turbines*.

[Zenodo v1.0.0](https://doi.org/10.5281/zenodo.25405289) · [Citation](CITATION.cff) · [MIT license](LICENSE) · [Data sources and formats](https://github.com/nulha/hwasun-scada-condition-monitoring/blob/v1.0.0/README.md#data-not-included)

## Reproduce Tables 2–5 and Figures 2–3

Run these commands from the repository root in a Python 3.12 virtual environment. They use the [processed results](work/) and write LaTeX rows and plots to `paper/`.

```bash
python -m pip install numpy==2.5.5 pandas==3.1.1 matplotlib==3.11.2
python -I scripts/make_main_tables.py
TAG=_r1 SENS=_r0,_r3 python -I scripts/make_sota_tables.py work/sota work/paper/case_events.csv paper/tables
python -I scripts/rev1_fig2.py . paper/rev1
python -I scripts/rev1_paper_sup_det.py
```

To train the models, install the [full set of dependencies](requirements.txt) and follow the [v1.0.0 workflow](https://github.com/nulha/hwasun-scada-condition-monitoring/blob/v1.0.0/README.md#execution-order), which uses earlier table and figure numbers.

## Tables and figures in the revised manuscript

| Reference | Analysis | Source |
|---|---|---|
| Tables 2–4 | Prediction error, fault detection and residual scales | [Tables](scripts/make_main_tables.py) · [19 combinations](scripts/rev1_det_d9.py#L25-L26) |
| Table 5 | False alarm and detection rates across seven methods | [Selection and aggregation](scripts/make_sota_tables.py#L71-L95) |
| Figures 1 and 4 | Monitoring workflow and field case study | [Workflow](scripts/make_paper_figs.py#L51-L106) · [Field study](scripts/make_paper_figs.py#L312-L350) |
| Figures 2 and 3 | Injected faults and false alarm targets | [Faults](scripts/rev1_fig2.py) · [Curves](scripts/rev1_paper_sup_det.py#L210-L227) |
| Table A1 | SCADA labeling rules | [Labeling](scripts/prepare_data.py#L597-L697) |
| Tables A2–A3 | Time since training and benchmark tuning | [Accuracy](work/rev1/acc/a1_nmae_by_quarter.csv) · [Tuning](work/rev1/ret/tune/tables/tuned_acc.csv) |
| Table A4 | Power sensitivity to air density | [Measurements](work/rev1/acc/a5_elasticity_regime_regressions.csv) · [Models](work/rev1/acc/a10_model_elasticity.csv) |
| Tables S1–S4 | Evaluation units, operating hours, exclusions and constraint weights | [Units](scripts/rev1_acc_a3_units.py) · [Hours](work/paper/unit_ophours.csv) · [Weights](work/rev1/acc/a4_beta_by_fold.csv) |
| Tables S5–S10 | Detection rates, alarm delays and wind speed sensitivity | [Detection analyses](scripts/rev1_paper_sup_det.py) |
| Table S11 | Field events and temperature | [Stations](scripts/rev1_acc_a8_obs.py) · [Temperature corrections](scripts/rev1_acc_a9_obs.py) |

**Table 5** compares IEC+B, GBM+B, GP (using its predictive standard deviation), NN+B, NN+S, LSTM+S and PINN+S. B and S denote binned and slope-based residual scales, respectively. [Table S9](scripts/rev1_paper_sup_det.py#L318-L336) replaces GP and LSTM+S with GBM+S and PINN+BW.
