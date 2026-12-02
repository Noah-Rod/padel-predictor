"""Turning the feature store into a train/test split, and scoring it.

The split is strictly chronological. A random split would let a match from
March inform a prediction about a match in February, which inflates every metric
and is the single easiest way to fool yourself in this kind of project.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from padel_predictor.common.features import FEATURE_COLUMNS, TARGET_COLUMN, labelled
from padel_predictor.common.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Split:
    """A chronological train/test split of the labelled feature rows."""

    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    meta_test: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)
    #: Every column of the training rows (dates, tournaments), aligned with x_train.
    meta_train: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.x_train), "test": len(self.x_test)}


def time_split(features: pd.DataFrame, test_fraction: float = 0.2) -> Split:
    """Split labelled features by time: oldest rows train, newest rows test."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    data = labelled(features).sort_values(["played_at", "match_id"], kind="stable")
    if data.empty:
        raise ValueError("no labelled feature rows available to train on")

    n_test = max(1, int(round(len(data) * test_fraction)))
    if n_test >= len(data):
        raise ValueError(
            f"test_fraction {test_fraction} leaves no training rows for {len(data)} matches"
        )
    cutoff = tournament_boundary(data, len(data) - n_test)
    train, test = data.iloc[:cutoff], data.iloc[cutoff:]

    return Split(
        x_train=train[list(FEATURE_COLUMNS)].reset_index(drop=True),
        y_train=train[TARGET_COLUMN].astype(int).reset_index(drop=True),
        x_test=test[list(FEATURE_COLUMNS)].reset_index(drop=True),
        y_test=test[TARGET_COLUMN].astype(int).reset_index(drop=True),
        train_end=train["played_at"].max(),
        test_start=test["played_at"].min(),
        test_end=test["played_at"].max(),
        meta_test=test.reset_index(drop=True),
        meta_train=train.reset_index(drop=True),
    )


def tournament_boundary(data: pd.DataFrame, cutoff: int) -> int:
    """Move a row cutoff to the nearest tournament boundary.

    A tournament is never split between train and test: its early rounds would
    otherwise inform the evaluation of its late rounds through Elo and form.
    A boundary is a row before which every tournament that started has also
    ended. Several tournaments run in the same week (a P2 and a FIP Gold), so
    their rows interleave in time order, and a row where only the name
    changes is no boundary at all. Rows without a tournament bind nothing.
    Falls back to the row cutoff when no boundary leaves both sides non-empty.
    """
    if "tournament" not in data.columns or cutoff <= 0 or cutoff >= len(data):
        return cutoff
    names = data["tournament"].astype("string").fillna("").to_numpy()
    last = {name: i for i, name in enumerate(names) if name}
    boundaries, reach = [], -1
    for i, name in enumerate(names):
        # `reach`: the last row of any tournament seen before row i.
        if i > 0 and reach < i:
            boundaries.append(i)
        if name:
            reach = max(reach, last[name])
    if not boundaries:
        return cutoff
    return min(boundaries, key=lambda i: (abs(i - cutoff), i))


def with_features(split: Split, columns: tuple[str, ...]) -> Split:
    """The same split with only ``columns`` as model inputs (for ablations)."""
    unknown = sorted(set(columns) - set(split.x_train.columns))
    if unknown:
        raise ValueError(f"not model features: {unknown}; expected some of {FEATURE_COLUMNS}")
    return dataclasses.replace(
        split, x_train=split.x_train[list(columns)], x_test=split.x_test[list(columns)]
    )


def unseen_by(split: Split, train_end: pd.Timestamp | None) -> np.ndarray:
    """Mask of the test rows a model trained up to ``train_end`` has never seen.

    The test set is the newest share of the store, so it moves whenever older
    history is backfilled: a champion trained before the backfill may have been
    fitted on matches that are test matches now. Scoring it on those would
    flatter it and block a fairly evaluated candidate.

    A row counts as unseen when it was played strictly after ``train_end`` and
    its tournament has no match on or before it, the same rule the split uses
    for train and test. ``None`` (training end not recorded) keeps every row.
    """
    keep = np.ones(len(split.y_test), dtype=bool)
    meta = split.meta_test
    if train_end is None or pd.isna(train_end) or "played_at" not in meta.columns:
        return keep
    end = pd.Timestamp(train_end)
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    seen = (pd.to_datetime(meta["played_at"], utc=True) <= end).to_numpy()
    if "tournament" in meta.columns:
        names = meta["tournament"].astype("string").fillna("")
        touched = set(names[seen]) - {""}
        seen = seen | names.isin(touched).to_numpy()
    return keep & ~seen


def classification_metrics(y_true: pd.Series, proba: np.ndarray) -> dict[str, float]:
    """Metrics for a binary probabilistic classifier.

    ``roc_auc`` is undefined when the holdout contains a single class, in which
    case it is reported as ``nan`` rather than crashing the run.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "roc_auc": auc,
        "brier": float(brier_score_loss(y, p)),
    }


def provider_elo_probabilities(split: Split) -> tuple[np.ndarray, float]:
    """The provider-Elo baseline on exactly the test matches, and its coverage.

    Uses ``provider_elo_prob`` from the feature store: the probability implied
    by the provider's Elo in the last snapshot published *before* each match
    (see :func:`padel_predictor.common.features.attach_rankings`). A test match
    without a snapshot for all four players gets 0.5 -- the provider knows
    nothing about it -- so the baseline is scored on the same rows as the model
    rather than on a friendlier subset.
    """
    if "provider_elo_prob" not in split.meta_test.columns:
        return np.full(len(split.y_test), 0.5), 0.0
    raw = pd.to_numeric(split.meta_test["provider_elo_prob"], errors="coerce").to_numpy(float)
    coverage = float(np.isfinite(raw).mean()) if len(raw) else 0.0
    return np.where(np.isfinite(raw), raw, 0.5), coverage


def rated_by_provider(split: Split) -> np.ndarray:
    """Mask of the test matches the provider has a rating for, for all four players.

    The success criterion and the first promotion are judged on these matches:
    on the others the provider's probability is a 0.5 fill, and beating a coin
    flip there says nothing about beating the provider.
    """
    if "provider_elo_prob" not in split.meta_test.columns:
        return np.zeros(len(split.y_test), dtype=bool)
    raw = pd.to_numeric(split.meta_test["provider_elo_prob"], errors="coerce").to_numpy(float)
    return np.isfinite(raw)


def baseline_metrics(split: Split) -> dict[str, float]:
    """Metrics for the baselines any real model has to beat.

    * ``majority``: always predict the more common training outcome.
    * ``elo``: the in-house Elo expectation from ``elo_diff``.
    * ``provider_elo``: the data provider's own Elo as published before each
      match -- the bar in the success criterion.

    The provider's Elo and the in-house Elo are also scored on the matches the
    provider has a rating for (``*_rated_*``): that is the bar, and the in-house
    Elo on the same matches shows whether a difference comes from the model or
    from which matches are counted.
    """
    majority_rate = float(split.y_train.mean())
    majority = classification_metrics(split.y_test, np.full(len(split.y_test), majority_rate))

    elo_prob = 1.0 / (1.0 + 10.0 ** (-split.x_test["elo_diff"].to_numpy() / 400.0))
    elo = classification_metrics(split.y_test, elo_prob)

    provider_prob, coverage = provider_elo_probabilities(split)
    provider = classification_metrics(split.y_test, provider_prob)

    rated = rated_by_provider(split)
    if rated.any():
        y_rated = split.y_test.to_numpy()[rated]
        provider_rated = classification_metrics(y_rated, provider_prob[rated])
        elo_rated = classification_metrics(y_rated, elo_prob[rated])
    else:
        provider_rated = elo_rated = dict.fromkeys(provider, float("nan"))

    return {
        **{f"baseline_majority_{k}": v for k, v in majority.items()},
        **{f"baseline_elo_{k}": v for k, v in elo.items()},
        **{f"baseline_provider_elo_{k}": v for k, v in provider.items()},
        "baseline_provider_elo_coverage": coverage,
        "baseline_provider_elo_rated_rows": float(rated.sum()),
        **{f"baseline_provider_elo_rated_{k}": v for k, v in provider_rated.items()},
        **{f"baseline_elo_rated_{k}": v for k, v in elo_rated.items()},
    }


def per_match_log_loss(y_true: pd.Series, proba: np.ndarray) -> np.ndarray:
    """Log loss of every single prediction, so differences can be resampled."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap_log_loss_difference(
    y_true: pd.Series,
    model_proba: np.ndarray,
    baseline_proba: np.ndarray,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap of ``log_loss(model) - log_loss(baseline)`` on the test set.

    Matches are resampled with replacement and both predictors are scored on the
    same resample, so the interval reflects how much the *difference* moves
    with the choice of test matches. Negative means the model is better; the
    model beats the baseline only if the whole interval is below zero.
    """
    diff = per_match_log_loss(y_true, model_proba) - per_match_log_loss(y_true, baseline_proba)
    if len(diff) == 0:
        nan = float("nan")
        return {"mean": nan, "ci_low": nan, "ci_high": nan, "beats_baseline": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(samples, len(diff)))
    means = diff[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "beats_baseline": float(high < 0.0),
    }


def covered_comparison(
    y_true: pd.Series,
    model_proba: np.ndarray,
    provider_raw: np.ndarray,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Model against provider Elo on only the matches the provider has a rating for.

    This is the success criterion. The comparison on all test matches fills a
    missing provider rating with 0.5, and a coin flip on those matches flatters
    the model: at MS2 it turned a gap of +0.018 on the rated matches into
    -0.064 overall. Scoring both on the rated matches alone answers whether the
    model beats the provider where the provider has something to say.
    ``provider_raw`` is NaN where it has not.
    """
    covered = np.isfinite(provider_raw)
    n = int(covered.sum())
    nan = float("nan")
    if n == 0:
        return {
            "covered_rows": 0.0,
            "covered_model_log_loss": nan,
            "covered_provider_elo_log_loss": nan,
            "covered_model_accuracy": nan,
            "covered_provider_elo_accuracy": nan,
            "covered_vs_provider_elo_log_loss_diff": nan,
            "covered_vs_provider_elo_ci_low": nan,
            "covered_vs_provider_elo_ci_high": nan,
            "covered_beats_provider_elo": 0.0,
        }
    y = pd.Series(np.asarray(y_true)[covered])
    model = np.asarray(model_proba)[covered]
    provider = provider_raw[covered]
    gap = bootstrap_log_loss_difference(
        y, model, provider, samples=samples, confidence=confidence, seed=seed
    )
    return {
        "covered_rows": float(n),
        "covered_model_log_loss": float(per_match_log_loss(y, model).mean()),
        "covered_provider_elo_log_loss": float(per_match_log_loss(y, provider).mean()),
        "covered_model_accuracy": float(((model >= 0.5) == (y.to_numpy() == 1)).mean()),
        "covered_provider_elo_accuracy": float(((provider >= 0.5) == (y.to_numpy() == 1)).mean()),
        "covered_vs_provider_elo_log_loss_diff": gap["mean"],
        "covered_vs_provider_elo_ci_low": gap["ci_low"],
        "covered_vs_provider_elo_ci_high": gap["ci_high"],
        "covered_beats_provider_elo": gap["beats_baseline"],
    }
