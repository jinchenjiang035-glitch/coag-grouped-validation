# Analysis pipeline (grouped-validation case study)

Main figures in the manuscript are **Fig. 1–5**; supplementary figures are **Fig. S1–S2**. Older filenames (`fig2_`, `fig4_`, `fig6_`) are unchanged; see `figures/figure_number_map.md`.

## Clean run

Place raw data as in `analysis/config.py` (a `feasibility_check` directory next to this repository, containing `9X9.XLS` and the NAIADES unzip). From the repository root:

```powershell
$env:MPLBACKEND='Agg'
python analysis/run_all.py
```

`run_all.py` runs `run_pipeline.py`, then the Table S7 scripts (`edwards_logo_alt_learners.py`, `si_edwards_replicate_noise_rf.py`, `si_edwards_rounding_missingness.py`), then `review_sensitivity.py` and `review_round2.py` (Tables S5, S8–S9), `stratum_logo_bootstrap.py` (Section 4.3 stratum intervals), and `refresh_manuscript_figures.py` (Fig. 1–5 and Fig. S1–S2). Optional: `SKIP_REPLICA_LOGO=1` reuses the existing sheet table.

The stratum intervals do not need the NECSD workbook. From the repository root:

```powershell
python analysis/stratum_logo_bootstrap.py
```

That resamples `tables/si_edwards_logo_oof_stratum.csv` (stored leave-one-group-out predictions; B = 10,000, seed 42, no refit) and writes `tables/si_edwards_logo_stratum_bootstrap.csv`. `--from-parquet` rebuilds the prediction table from `outputs/processed` after a local pipeline run.

Primary Edwards specification: in-fold one-hot coagulant type, seed **42**. Integer-code forests are a sensitivity in `table3_edwards_cv_metrics.csv`.

## Outputs

| Asset | File |
|-------|------|
| Table 3 | `tables/table3_edwards_cv_metrics.csv` |
| Fold-specific mean dummy | `tables/si_edwards_logo_mean_baselines.csv` |
| CoagOpt piecewise lookup | `tables/table_coagopt_piecewise_lookup.csv` |
| Stimela k(d) | `tables/table_stimela_ratio_by_coag_dos.csv` |
| Replica row vs sheet balance | `tables/si_replica_sheet_row_balance.csv` |
| Fig. 1 | `figures/fig1_audit_scope.png` |
| Fig. 2 (file `fig4_…`) | CoagOpt lookup |
| Fig. 3 (file `fig5_…`) | Stimela remaining fraction |
| Fig. 4 (file `fig2_…`) | Edwards LOGO |
| Fig. 5 (file `fig6_…`) | Replica sheets |
| Fig. S2 (file `fig3_shap_summary.png`) | In-sample SHAP |
| Section 4.3 stratum intervals | `tables/si_edwards_logo_stratum_bootstrap.csv` |
| Stored LOGO predictions for that bootstrap | `tables/si_edwards_logo_oof_stratum.csv` |

This table is not a full listing of `tables/`. `si_edwards_rounding_groups.csv` is printed as Table S7(d). `si_edwards_dropped_rows.csv` is an intermediate complete-case contrast (330 dropped rows; inlet-turbidity median 12.0 NTU versus 6.6 NTU in the 1,093 retained jars). Those medians are stated in Section 3.2; the file is not a numbered supplementary table.
