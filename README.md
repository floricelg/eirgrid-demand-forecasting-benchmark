# EirGrid: model governance, seasonal adaptation and asymmetric risk

Private verification package for the revised manuscript **Guvernanța inteligenței artificiale în prognoza cererii de energie electrică: risc economic și utilizarea eficientă a resurselor în perspectiva economiei circulare**.

## Two separate protocols

- `rezultate_referinta/`: original frozen-model protocol with independent calibration, used for H3, quantitative coverage and the governance matrix; the original Ridge grid is 0.1, 10, 100.
- `rezultate_refit_referinta/`: experimental extended-history protocol completed by the researcher on 23 December 2026, used for H1–H2 and directional exposure. Ridge tuning uses the extended grid. The fixed and refitted models in each comparison use the same selected configuration. The refit uses all target labels strictly preceding first test issuance's latest observation; no in-test refitting. These predictions are point forecasts and must not be joined to the original residual quantile offsets. The common test grid is 5,376 quarter-hour targets from 6 November to 31 December 2025 UTC at all three horizons.
- Four full refit runs (seeds 13, 37, 73 latency zero; seed 13 latency 1 quarter-hour) plus one auxiliary classical-only run are archived. The latter is not used for final results.

## Reproduce the article's tables and six figures without retraining

Use Python 3.12 and the archive-reproduction dependency set, from this folder:

```bash
python -m pip install -r requirements-reproduce.txt
python -m unittest discover -s tests -v
python scripturi/reproduce_manuscript.py
```

The command independently recalculates metrics and validates temporal lineage against the workbook. It preserves reference runs and writes separate regenerated results to `rezultate_reproduse/`, `rezultate_refit_reproduse/` and `figuri_manuscris_reproduse/`. It verifies the original tables, quantile offsets, H3 interaction analysis and the new point-forecast metrics and paired tests. See the accompanying verification logs; reproducing tables from archived forecasts is not a new independent model training.

Figures exactly as embedded in the manuscript: `figuri_manuscris/figura_1.png` through `figura_6.png`. Figure 1 describes the initial partitions; figures 2 and 5 use the supplementary refit; figures 3, 4 and 6 use the original frozen/calibrated analysis. Figures are generated from documented archives; different fonts may affect pixel layout.

## Input data and permissions

Source: EirGrid, *System and Renewable Data Reports*, 2025 quarter-hourly workbook, sheet System Data, Ireland IE Demand (MW), DateTime and GMT Offset.
Portal: https://www.eirgrid.ie/grid/system-and-renewable-data-reports
File: `date/System-Data-Qtr-Hourly-2025-v12(4).xlsx`.
SHA-256: `11eec44649426878e850f23949e3cbef9388252313062ab98a719dc405ceb6cc`.

The workbook and predictions containing measured demand are included here for private verification using the researcher's supplied copy. Rights to public redistribution have not been independently established. Before making a GitHub repository public, confirm EirGrid reuse/redistribution terms, obtain coauthor approval and agree on licensing. The .gitignore excludes the source workbook and raw prediction archives; if rights are not confirmed, do not add them to public Git. Archive reproduction needs those files locally. The package is not a public release and no files have been published on GitHub.

## Optional model retraining

The source hashes in the refit experiment configurations were verified against the supplied scripts. The original runs used Python 3.14.7, NumPy 2.5.3, pandas 2.3.3, scikit-learn 1.10.0 and PyTorch 2.16.0+cpu. See `requirements-original-recorded.txt`. A separate environment should be used for training rather than the pinned archive-verification environment. The original Windows runs were completed by the researcher; independent full model retraining on a fresh machine was not performed for this package.

```bash
python scripturi/run_experiments.py --stage all --seeds 13 37 73 --epochs 40 --stride 1 --latency 0
python scripturi/run_experiments.py --stage all --seeds 13 --epochs 40 --stride 1 --latency 1
python scripturi/seasonal_refit.py --stage all --seeds 13 37 73 --epochs 40 --stride 1 --latency 0
python scripturi/seasonal_refit.py --stage all --seeds 13 --epochs 40 --stride 1 --latency 1
python scripturi/compare_refit_runs.py rezultate_refit_referinta/all_stride1_latency0/seed_13 rezultate_refit/all_stride1_latency0/seed_13
```

New runs are written into separate directories. Repeat compare_refit_runs for each full run, and compare_retraining.py for the original protocol. Differences on a different platform or dependency version must be investigated. Neither method guarantees external validity.

## Scientific limitations

The comparison is retrospective after prior inspection of the test set. One year, no weather predictors, limited effectively independent days, no causal estimate of economic benefits; marginal quantile calibration is assessed only in the original protocol. The governance thresholds are illustrative. Integrated directional forecast errors (MWh/day) are not measured wasted energy, monetary costs or emissions avoided.
