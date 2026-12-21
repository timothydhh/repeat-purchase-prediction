"""Models, baselines, tuning and threshold selection (KDD step 4).

Every model is a scikit-learn `Pipeline` with a `ColumnTransformer` followed
by the classifier (step name ``clf``).  Because preprocessing lives inside the
pipeline, fitting the pipeline on the training rows fits the scaler on the
training rows only; validation and test rows are merely transformed.

Selection protocol (no peeking at the test set):
* hyper-parameters   : grid search, score = Average Precision on validation
* decision threshold : maximises F1 on validation predictions
* the test set is scored once, after both choices are fixed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config

# Models that need log1p + standardisation (distance / Gaussian assumptions).
# Trees are invariant to monotone transformations, so they get raw features.
SCALED_MODELS = {"Logistic Regression", "LDA", "Gaussian NB", "Recency-only LR"}


# --------------------------------------------------------------------------
# Pipeline construction
# --------------------------------------------------------------------------
def make_estimator(name: str, n_jobs: int | None = -1):
    """Fresh, un-tuned estimator for a model name (random_state fixed)."""
    seed = config.SEED
    if name in ("Logistic Regression", "Recency-only LR"):
        return LogisticRegression(max_iter=2000, random_state=seed)
    if name == "LDA":
        return LinearDiscriminantAnalysis()
    if name == "Gaussian NB":
        return GaussianNB()
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    if name == "Majority class":
        return DummyClassifier(strategy="most_frequent")
    raise KeyError(f"Unknown model '{name}'")


def make_preprocessor(features: list[str], scale: bool) -> ColumnTransformer:
    """Column-wise preprocessing restricted to `features` (original order kept).

    scale=True : log1p + StandardScaler on skewed numerics, StandardScaler on
                 customer_age_days, binary is_uk passed through.
    scale=False: every selected feature passed through unchanged (trees).
    """
    if not scale:
        return ColumnTransformer([("raw", "passthrough", list(features))])

    log_cols = [f for f in config.LOG_FEATURES if f in features]
    scale_cols = [f for f in config.SCALE_ONLY_FEATURES if f in features]
    bin_cols = [f for f in config.BINARY_FEATURES if f in features]
    steps = []
    if log_cols:
        log_scale = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                              ("scale", StandardScaler())])
        steps.append(("log_scale", log_scale, log_cols))
    if scale_cols:
        steps.append(("scale", StandardScaler(), scale_cols))
    if bin_cols:
        steps.append(("binary", "passthrough", bin_cols))
    return ColumnTransformer(steps)


def build_pipeline(name: str, features: list[str] | None = None,
                   n_pca: int | None = None, n_jobs: int | None = -1) -> Pipeline:
    """Preprocessing + classifier (+ optional PCA) for model `name`.

    `n_pca` is only used by the PCA experiment; PCA always runs on the
    standardised features, so scaling is switched on for every model then.
    """
    features = list(features if features is not None else config.FEATURES)
    if name == "Recency-only LR":
        features = ["recency_days"]
    scale = name in SCALED_MODELS or n_pca is not None
    steps = [("prep", make_preprocessor(features, scale))]
    if n_pca is not None:
        steps.append(("pca", PCA(n_components=n_pca, random_state=config.SEED)))
    steps.append(("clf", make_estimator(name, n_jobs)))
    return Pipeline(steps)


def predict_scores(estimator, X: pd.DataFrame) -> np.ndarray:
    """Probability of the positive class (repeat purchase)."""
    return estimator.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------
@dataclass
class FittedModel:
    """A tuned model together with everything chosen on the validation set."""
    name: str
    kind: str                                  # 'model' or 'baseline'
    estimator: Pipeline
    best_params: dict
    val_ap: float
    threshold: float
    tuning: pd.DataFrame = field(default_factory=pd.DataFrame)


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold that maximises F1 on the given (validation) data.

    Predictions are `score >= threshold`.  Ties in F1 resolve to the lowest
    threshold seen first by `precision_recall_curve` (higher recall).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]        # align with thresholds
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(f1))])


def tune_model(name: str, X_train, y_train, X_val, y_val, n_jobs: int | None = -1,
               logger=None) -> FittedModel:
    """Grid search on validation AP; returns the best pipeline fitted on train."""
    grid_key = "Logistic Regression" if name == "Recency-only LR" else name
    grid = list(ParameterGrid(config.PARAM_GRIDS[grid_key]))
    rows, best = [], None
    for params in grid:
        pipe = build_pipeline(name, n_jobs=n_jobs).set_params(**params)
        pipe.fit(X_train, y_train)
        ap = average_precision_score(y_val, predict_scores(pipe, X_val))
        rows.append({"model": name, **{k.replace("clf__", ""): v for k, v in params.items()},
                     "val_ap": ap})
        if best is None or ap > best[0]:                  # strict '>' keeps the first best
            best = (ap, params, pipe)
    ap, params, pipe = best
    scores = predict_scores(pipe, X_val)
    if logger:
        logger.info("  %-20s best val AP %.4f  params=%s", name, ap, params)
    return FittedModel(name=name, kind="baseline" if name == "Recency-only LR" else "model",
                       estimator=pipe, best_params=params, val_ap=float(ap),
                       threshold=choose_threshold(y_val, scores),
                       tuning=pd.DataFrame(rows))


def fit_majority_baseline(X_train, y_train, X_val, y_val) -> FittedModel:
    """Majority-class baseline: predicts the training majority class for everyone.

    Its scores are constant (0 or 1), so AP equals the base rate, Lift@10% is 1
    and ROC-AUC is 0.5.  The hard prediction is the majority label, i.e. a
    fixed threshold of 0.5 (no tuning needed).
    """
    pipe = build_pipeline("Majority class").fit(X_train, y_train)
    ap = average_precision_score(y_val, predict_scores(pipe, X_val))
    return FittedModel(name="Majority class", kind="baseline", estimator=pipe,
                       best_params={}, val_ap=float(ap), threshold=0.5)


def fit_all(X_train, y_train, X_val, y_val, n_jobs: int | None = -1,
            logger=None) -> dict[str, FittedModel]:
    """Tune the five models and fit the two baselines (train/val only)."""
    fitted: dict[str, FittedModel] = {}
    for name in config.MODEL_NAMES:
        fitted[name] = tune_model(name, X_train, y_train, X_val, y_val, n_jobs, logger)
    fitted["Majority class"] = fit_majority_baseline(X_train, y_train, X_val, y_val)
    fitted["Recency-only LR"] = tune_model("Recency-only LR", X_train, y_train, X_val, y_val,
                                           n_jobs, logger)
    return fitted


def select_best_model(fitted: dict[str, FittedModel]) -> str:
    """Name of the model (not baseline) with the highest validation AP."""
    candidates = {n: fitted[n].val_ap for n in config.MODEL_NAMES}
    return max(candidates, key=candidates.get)


def refit_with_params(name: str, params: dict, X, y, n_jobs: int | None = -1,
                      n_pca: int | None = None) -> Pipeline:
    """Fit a fresh pipeline with fixed hyper-parameters (used by the PCA experiment)."""
    pipe = build_pipeline(name, n_pca=n_pca, n_jobs=n_jobs).set_params(**params)
    return clone(pipe).fit(X, y)
