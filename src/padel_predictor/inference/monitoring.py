"""Monitoring: is the champion still served data like the data it learned from?

Run daily after the inference pipeline (``padel monitor``) and shown live on the
front end's *Monitoring* view. Everything is read back from the feature store
and the registry, so the report needs no state of its own:

* **Feature drift.** For every model input, the population stability index
  (PSI) between the rows the champion was trained on (the finished matches of
  the ``monitoring.reference_days`` up to its ``train_end``) and the rows of the
  last ``monitoring.window_days``: the matches played since and the scheduled
  ones it is serving now. The reference stops a year back because the in-house
  Elo spreads out and partnership counts grow as history accumulates; against
  the first seasons both would look drifted forever.
* **Prediction drift.** The same index on the favourite's predicted chance,
  ``max(p, 1 - p)``. The side a pair is put on is a hash, so ``p`` itself is
  symmetric around 0.5; how sure the model is, is what can drift.
* **Live performance.** The stored predictions of the window scored against the
  results (the track record), next to the log loss the champion had on its test
  set and next to the provider's Elo on the matches it rates.
* **Freshness.** The last finished match and the newest ranking snapshot, so a
  source that stopped delivering shows up as a date that no longer moves.

The verdict is a signal for a person, not a retraining trigger: the training
pipeline already retrains after every feature run and promotes a candidate only
when it beats the champion on matches neither has seen. What drift tells that
retraining does not is that the *inputs* changed -- a source that stopped
sending ranking points, a new mix of tiers -- which a retrained model would
quietly learn instead of anyone fixing it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from padel_predictor.common import storage
from padel_predictor.common.config import (
    MonitoringConfig,
    PipelineConfig,
    Settings,
    get_pipeline_config,
    get_settings,
)
from padel_predictor.common.features import FEATURE_COLUMNS, TARGET_COLUMN, build_feature_frame
from padel_predictor.common.logging import get_logger
from padel_predictor.inference.dashboard import score_predictions
from padel_predictor.inference.predict import Predictor, load_history

logger = get_logger(__name__)

#: The prediction-drift row of the drift table.
PREDICTION = "favourite_chance"

STABLE = "stable"
MODERATE = "moderate"
SIGNIFICANT = "significant"
NOT_JUDGED = "not judged"
_SEVERITY = {NOT_JUDGED: -1, STABLE: 0, MODERATE: 1, SIGNIFICANT: 2}

#: A bin's share is floored at this before the logarithm, so a bin that is
#: empty on one side counts as very rare instead of making the index infinite.
_MIN_SHARE = 1e-4

DRIFT_COLUMNS: tuple[str, ...] = ("feature", "psi", "status", "reference_mean", "current_mean")
LIVE_KEYS: tuple[str, ...] = (
    "matches",
    "accuracy",
    "log_loss",
    "rated",
    "log_loss_rated",
    "provider_log_loss_rated",
)


# --------------------------------------------------------------------------- #
# Population stability index
# --------------------------------------------------------------------------- #
def _finite(values: Any) -> np.ndarray:
    array = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    return array[np.isfinite(array)]


def bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Inner bin edges taken from the reference distribution.

    A feature with at most ``bins`` distinct values (the tier, a small
    partnership count) gets one bin per value, cut halfway between them; any
    other is cut at the reference's quantiles, so each bin holds about the same
    share of the training rows.
    """
    values = np.unique(reference)
    if len(values) <= bins:
        return (values[:-1] + values[1:]) / 2.0
    return np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)[1:-1]))


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The share of ``values`` in each bin; the outer bins are open-ended."""
    index = np.searchsorted(edges, values, side="right")
    return np.bincount(index, minlength=len(edges) + 1) / len(values)


def population_stability_index(reference: Any, current: Any, bins: int = 10) -> float:
    """PSI of ``current`` against ``reference``: sum of (a - e) * ln(a / e) over the bins.

    0 when both are distributed alike. Missing values are left out on both
    sides; ``nan`` when either side has no value at all.
    """
    ref, cur = _finite(reference), _finite(current)
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    edges = bin_edges(ref, bins)
    expected = np.clip(bin_shares(ref, edges), _MIN_SHARE, None)
    actual = np.clip(bin_shares(cur, edges), _MIN_SHARE, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_status(psi: float, config: MonitoringConfig) -> str:
    """The usual reading of a PSI, with the thresholds from ``monitoring``."""
    if not np.isfinite(psi):
        return NOT_JUDGED
    if psi >= config.psi_significant:
        return SIGNIFICANT
    if psi >= config.psi_moderate:
        return MODERATE
    return STABLE


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
def _empty_drift() -> pd.DataFrame:
    return pd.DataFrame(columns=list(DRIFT_COLUMNS))


def _empty_live() -> dict[str, float]:
    return {key: (0.0 if key in {"matches", "rated"} else float("nan")) for key in LIVE_KEYS}


@dataclass(frozen=True)
class MonitoringReport:
    """Drift, live performance and freshness of the champion, as of ``generated_at``."""

    model_version: str
    model_trained_to: pd.Timestamp | None
    generated_at: pd.Timestamp
    window_days: int
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    reference_rows: int
    reference_start: pd.Timestamp | None
    reference_end: pd.Timestamp | None
    #: Finished matches in the window plus the scheduled ones being served.
    current_rows: int
    scheduled_rows: int
    min_rows: int
    #: One row per model input and one for the prediction (:data:`PREDICTION`).
    drift: pd.DataFrame = field(default_factory=_empty_drift)
    #: The stored predictions of the window, scored (:data:`LIVE_KEYS`).
    live: dict[str, float] = field(default_factory=_empty_live)
    #: The champion's log loss on its own test set, when it was recorded.
    expected_log_loss: float | None = None
    max_log_loss_increase: float = 0.05
    last_finished_match: pd.Timestamp | None = None
    newest_ranking: pd.Timestamp | None = None
    thresholds: tuple[float, float] = (0.1, 0.25)

    @property
    def judged(self) -> bool:
        """Enough rows on both sides for the index to mean something."""
        return self.reference_rows >= self.min_rows and self.current_rows >= self.min_rows

    @property
    def status(self) -> str:
        """The worst drift status over every input and the prediction."""
        if not self.judged or self.drift.empty:
            return NOT_JUDGED
        return max(self.drift["status"], key=lambda status: _SEVERITY.get(status, -1))

    def drifted(self, status: str) -> list[str]:
        """Features (and the prediction) whose drift is exactly ``status``."""
        if not self.judged:
            return []
        return self.drift.loc[self.drift["status"] == status, "feature"].tolist()

    @property
    def performance_alert(self) -> bool:
        """Live log loss worse than on the test set by more than the allowed margin."""
        live = self.live.get("log_loss", float("nan"))
        return (
            self.expected_log_loss is not None
            and self.live.get("matches", 0) >= self.min_rows
            and np.isfinite(live)
            and live - self.expected_log_loss > self.max_log_loss_increase
        )

    def headline(self, labels: dict[str, str] | None = None) -> str:
        """One line; the workflow turns a significant drift into a warning from it.

        ``labels`` renames the inputs for a reader (the front end); the step
        summary keeps the column names.
        """
        labels = labels or {}
        if not self.judged:
            return (
                f"Drift: not judged, {self.current_rows} matches in the last "
                f"{self.window_days} days and {self.reference_rows} the champion was "
                f"trained on (need {self.min_rows} each)."
            )
        significant = [labels.get(name, name) for name in self.drifted(SIGNIFICANT)]
        moderate = [labels.get(name, name) for name in self.drifted(MODERATE)]
        if not significant and not moderate:
            return "Drift: none."
        parts = []
        if significant:
            parts.append(f"significant in {', '.join(significant)}")
        if moderate:
            parts.append(f"moderate in {', '.join(moderate)}")
        return f"Drift: {'; '.join(parts)}."

    def to_markdown(self) -> str:
        trained = (
            f", trained on matches up to {self.model_trained_to.date()}"
            if self.model_trained_to is not None
            else ""
        )
        lines = [f"**{self.headline()}** Champion {self.model_version}{trained}.", ""]
        if self.reference_rows:
            lines.append(
                f"Reference: the champion's last {self.reference_rows:,} training matches "
                f"({_day(self.reference_start)} to {_day(self.reference_end)}). "
                f"Now: {self.current_rows:,} matches from {_day(self.window_start)}, "
                f"{self.current_rows - self.scheduled_rows:,} played and "
                f"{self.scheduled_rows:,} scheduled up to {_day(self.window_end)}."
            )
        else:
            lines.append("No finished match is known to be in the champion's training data.")
        if not self.drift.empty:
            lines += [
                "",
                "| Input | PSI | Status | Mean, trained on | Mean, now |",
                "| --- | ---: | --- | ---: | ---: |",
            ]
            for row in self.drift.itertuples(index=False):
                name = "favourite's predicted chance" if row.feature == PREDICTION else row.feature
                lines.append(
                    f"| {name} | {row.psi:.3f} | {row.status} "
                    f"| {row.reference_mean:.3f} | {row.current_mean:.3f} |"
                )
            moderate, significant = self.thresholds
            lines += [
                "",
                f"PSI below {moderate:g} is stable, from {moderate:g} moderate and from "
                f"{significant:g} significant drift (`monitoring` in `config/settings.yaml`).",
            ]
        lines += ["", self._live_markdown()]
        lines += [
            "",
            f"**Freshness:** last finished match {_day(self.last_finished_match)}, "
            f"newest ranking dated {_day(self.newest_ranking)}.",
        ]
        return "\n".join(lines)

    def _live_markdown(self) -> str:
        live = self.live
        matches = int(live.get("matches", 0))
        if not matches:
            return (
                f"**Live track record, last {self.window_days} days:** no stored prediction "
                "has a result yet."
            )
        text = (
            f"**Live track record, last {self.window_days} days:** {matches:,} matches scored "
            f"on the last prediction before each, favourite won {live['accuracy']:.1%}, "
            f"log loss {live['log_loss']:.3f}"
        )
        if self.expected_log_loss is not None:
            text += f" ({self.expected_log_loss:.3f} on the champion's test set)"
        rated = int(live.get("rated", 0))
        if rated:
            text += (
                f"; on the {rated:,} the provider rates, model {live['log_loss_rated']:.3f} "
                f"and provider Elo {live['provider_log_loss_rated']:.3f}"
            )
        text += "."
        if self.performance_alert:
            text += (
                f"\n\n**Performance: worse than on the test set** by more than "
                f"{self.max_log_loss_increase:g} log loss."
            )
        return text

    def metrics(self) -> dict[str, float]:
        """Flat numbers for the tracker: one run per day draws the drift over time."""
        out: dict[str, float] = {
            f"psi_{row.feature}": float(row.psi) for row in self.drift.itertuples(index=False)
        }
        out.update(
            {
                "reference_rows": float(self.reference_rows),
                "current_rows": float(self.current_rows),
                "scheduled_rows": float(self.scheduled_rows),
                "significant_drift": float(len(self.drifted(SIGNIFICANT))),
                "moderate_drift": float(len(self.drifted(MODERATE))),
                "performance_alert": float(self.performance_alert),
            }
        )
        out.update({f"live_{key}": float(value) for key, value in self.live.items()})
        if self.expected_log_loss is not None:
            out["expected_log_loss"] = float(self.expected_log_loss)
        return out


def _day(stamp: pd.Timestamp | None) -> str:
    return "-" if stamp is None or pd.isna(stamp) else str(pd.Timestamp(stamp).date())


def _recorded_log_loss(metadata: dict[str, Any]) -> float | None:
    try:
        value = float(metadata["log_loss"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def favourite_chance(probability_team_a: pd.Series) -> pd.Series:
    """How sure a prediction is, whichever side the favourite was put on."""
    p = probability_team_a.astype("float64")
    return p.where(p >= 0.5, 1.0 - p)


def live_performance(scored: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """The track record of the matches played between ``start`` and ``end``."""
    if scored.empty:
        return _empty_live()
    played_at = pd.to_datetime(scored["played_at"], utc=True)
    window = scored.loc[(played_at >= start) & (played_at <= end)]
    if window.empty:
        return _empty_live()
    rated = window.loc[window["provider_elo_prob"].notna()]
    return {
        "matches": float(len(window)),
        "accuracy": float(window["correct"].astype(float).mean()),
        "log_loss": float(window["log_loss"].mean()),
        "rated": float(len(rated)),
        "log_loss_rated": float(rated["log_loss"].mean()) if len(rated) else float("nan"),
        "provider_log_loss_rated": (
            float(rated["provider_log_loss"].mean()) if len(rated) else float("nan")
        ),
    }


def build_report(
    predictor: Predictor,
    features: pd.DataFrame,
    scored: pd.DataFrame,
    config: PipelineConfig | None = None,
    now: pd.Timestamp | None = None,
) -> MonitoringReport:
    """Compare the window's feature rows with the champion's training rows.

    Args:
        predictor: the champion, whose ``train_end`` marks its training rows.
        features: the feature frame of the whole history, finished and upcoming.
        scored: the stored predictions scored against the results
            (:func:`~padel_predictor.inference.dashboard.score_predictions`).
        now: the moment the report is made for; defaults to the current time.

    The reference is the finished matches of the ``reference_days`` up to the
    champion's ``train_end``: the most recent part of what it was fitted on. A
    champion without one (the provider's Elo, fitted on nothing) is compared
    with the ``reference_days`` before the window.
    """
    config = config or get_pipeline_config()
    monitoring = config.monitoring
    now = now or pd.Timestamp.now(tz="UTC")
    window_start = now.normalize() - pd.Timedelta(days=monitoring.window_days)
    window_end = now + pd.Timedelta(days=config.inference.horizon_days)
    train_end = predictor.handle.train_end
    common = {
        "model_version": predictor.model_version,
        "model_trained_to": train_end,
        "generated_at": now,
        "window_days": monitoring.window_days,
        "window_start": window_start,
        "window_end": window_end,
        "min_rows": monitoring.min_rows,
        "expected_log_loss": _recorded_log_loss(predictor.handle.metadata),
        "max_log_loss_increase": monitoring.max_log_loss_increase,
        "newest_ranking": _newest_ranking(predictor.rankings),
        "thresholds": (monitoring.psi_moderate, monitoring.psi_significant),
        "live": live_performance(scored, window_start, now),
    }
    if features.empty:
        return MonitoringReport(
            reference_rows=0,
            reference_start=None,
            reference_end=None,
            current_rows=0,
            scheduled_rows=0,
            **common,
        )

    played_at = pd.to_datetime(features["played_at"], utc=True)
    finished = features[TARGET_COLUMN].notna()
    reference_end = train_end if train_end is not None else window_start
    reference_start = reference_end - pd.Timedelta(days=monitoring.reference_days)
    in_reference = finished & (played_at > reference_start)
    in_reference &= (
        (played_at <= reference_end) if train_end is not None else (played_at < reference_end)
    )
    played = finished & (played_at >= window_start) & (played_at <= now)
    # The same window the inference pipeline predicts: today up to the horizon.
    scheduled = ~finished & (played_at >= now.normalize()) & (played_at <= window_end)

    reference = features.loc[in_reference]
    current = features.loc[played | scheduled]
    drift = _drift_table(predictor, reference, current, monitoring)

    report = MonitoringReport(
        reference_rows=len(reference),
        reference_start=played_at[in_reference].min() if len(reference) else None,
        reference_end=played_at[in_reference].max() if len(reference) else None,
        current_rows=len(current),
        scheduled_rows=int(scheduled.sum()),
        drift=drift,
        last_finished_match=played_at[finished].max() if finished.any() else None,
        **common,
    )
    logger.info("monitoring | %s", report.headline())
    return report


def _drift_table(
    predictor: Predictor,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    monitoring: MonitoringConfig,
) -> pd.DataFrame:
    if reference.empty or current.empty:
        return _empty_drift()
    columns = {name: (reference[name], current[name]) for name in FEATURE_COLUMNS}
    columns[PREDICTION] = (
        favourite_chance(predictor.probabilities(reference)),
        favourite_chance(predictor.probabilities(current)),
    )
    rows = []
    for name, (ref, cur) in columns.items():
        psi = population_stability_index(ref, cur, monitoring.bins)
        rows.append(
            {
                "feature": name,
                "psi": psi,
                "status": drift_status(psi, monitoring),
                "reference_mean": float(pd.to_numeric(ref, errors="coerce").mean()),
                "current_mean": float(pd.to_numeric(cur, errors="coerce").mean()),
            }
        )
    return pd.DataFrame(rows, columns=list(DRIFT_COLUMNS))


def _newest_ranking(rankings: pd.DataFrame | None) -> pd.Timestamp | None:
    if rankings is None or rankings.empty or "snapshot_date" not in rankings.columns:
        return None
    newest = pd.to_datetime(rankings["snapshot_date"], utc=True).max()
    return None if pd.isna(newest) else newest


# --------------------------------------------------------------------------- #
# The pipeline step
# --------------------------------------------------------------------------- #
def run(
    settings: Settings | None = None,
    config: PipelineConfig | None = None,
    track: bool = True,
    now: pd.Timestamp | None = None,
) -> MonitoringReport:
    """Build the report from the store and the registry, and log it as a run.

    With ``track`` the numbers go to the tracker as a ``monitoring`` run (W&B in
    production), one per day, so the drift of every input can be followed over
    time next to the training runs. Nothing is registered or promoted.
    """
    settings = settings or get_settings()
    config = config or get_pipeline_config()

    predictor = Predictor.load(settings, config)
    history = load_history(settings)
    features = build_feature_frame(history, config.features, rankings=predictor.rankings)
    stored = storage.read_dataset(settings.feature_store_uri, storage.PREDICTIONS)
    report = build_report(predictor, features, score_predictions(stored, features), config, now)
    if track:
        _track(report, settings, config)
    return report


def _track(report: MonitoringReport, settings: Settings, config: PipelineConfig) -> None:
    from padel_predictor.training import registry

    with registry.start_run(settings, name="monitoring", job_type="monitoring") as run:
        run.log_params(
            {
                "model_version": report.model_version,
                "model_trained_to": str(report.model_trained_to),
                **config.monitoring.model_dump(),
                "data_plan": settings.api_plan,
            }
        )
        run.log_metrics(report.metrics())
        run.set_tags({"drift": report.status, "data_plan": settings.api_plan})
