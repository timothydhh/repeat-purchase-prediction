"""Customer repeat-purchase prediction pipeline (COMP6140001 Data Mining final project).

Modules
-------
config          constants: paths, dates, feature lists, hyper-parameter grids
utils           small I/O and logging helpers
data_loading    reading the UCI Online Retail file and cleaning it
features        monthly snapshots, leakage-free features and 30-day labels
models          sklearn pipelines, baselines, tuning and threshold selection
evaluation      metrics, lift/gain, bootstrap, importance, success criteria
plots           all figures (200 dpi, one consistent style)
pca_experiment  optional PCA experiment, reported separately
extra_analysis  supplementary analyses (bootstrap intervals, deciles, diagnostics)
pipeline        orchestration used by run_all.py
"""
