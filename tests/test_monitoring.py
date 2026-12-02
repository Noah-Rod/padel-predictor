"""Monitoring: drift of the inputs and of the predictions, and the live track record."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from padel_predictor.cli import app
from padel_predictor.common.config import MonitoringConfig
from padel_predictor.common.features import FEATURE_COLUMNS, TARGET_COLUMN
from padel_predictor.features import pipeline as feature_pipeline
from padel_predictor.inference import monitoring
from padel_predictor.inference import pipeline as inference_pipeline
from padel_predictor.inference.monitoring import (
    MODERATE,
    NOT_JUDGED,
    PREDICTION,
    SIGNIFICANT,
    STABLE,
    build_report,
    drift_status,
    noise_level,
    population_stability_index,
)
from padel_predictor.inference.predict import Predictor
from padel_predictor.training import pipeline as training_pipeline
from padel_predictor.training.registry import ModelHandle

NOW = pd.Timestamp("2026-12-01T12:00:00Z")
TRAIN_END = pd.Timestamp("2026-06-30T00:00:00Z")


class StubModel:
    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p_a = 1.0 / (1.0 + np.exp(-x["elo_diff"].to_numpy() / 100.0))
        return np.column_stack([1.0 - p_a, p_a])


def predictor(config, train_end=TRAIN_END, metadata=None) -> Predictor:
    handle = ModelHandle(
        model=StubModel(),
        name="padel-match-winner",
        version="v7",
        alias="champion",
        train_end=train_end,
        metadata=metadata or {},
    )
    return Predictor(handle, config)


def feature_rows(start: str, end: str, n: int, seed: int, shift: float = 0.0, labelled=True):
    """``n`` feature rows spread evenly between two dates."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "match_id": [f"{start}-{seed}-{i}" for i in range(n)],
            "played_at": pd.date_range(start, end, periods=n, tz="UTC"),
            "elo_diff": rng.normal(shift, 100.0, n),
            "rank_points_diff": rng.normal(0.0, 3000.0, n),
            "form_diff": rng.uniform(-1.0, 1.0, n),
            "rest_days_diff": rng.normal(0.0, 5.0, n),
            "partnership_diff": rng.integers(-5, 6, n).astype(float),
            "tier_level": rng.choice([1.0, 2.0, 3.0, 4.0], n),
            "provider_elo_prob": rng.uniform(0.2, 0.8, n),
        }
    )
    frame[TARGET_COLUMN] = pd.array(rng.integers(0, 2, n) if labelled else [pd.NA] * n, "Int64")
    return frame


# --------------------------------------------------------------------------- #
# The index
# --------------------------------------------------------------------------- #
def test_the_same_distribution_does_not_drift():
    values = np.random.default_rng(0).normal(size=2000)
    assert population_stability_index(values, values) == pytest.approx(0.0)


def test_a_shifted_distribution_drifts_significantly():
    rng = np.random.default_rng(1)
    psi = population_stability_index(rng.normal(0, 1, 3000), rng.normal(1, 1, 3000))
    assert psi > 0.25


def test_two_samples_of_one_distribution_stay_stable():
    rng = np.random.default_rng(2)
    assert population_stability_index(rng.normal(0, 1, 3000), rng.normal(0, 1, 500)) < 0.1


def test_a_discrete_feature_gets_one_bin_per_value():
    """The tier mix: the same shares are stable, a new mix is not."""
    reference = np.array([1.0] * 250 + [2.0] * 250 + [3.0] * 250 + [4.0] * 250)
    # Smoothing leaves a trace when the sizes differ, far below any threshold.
    assert population_stability_index(reference, reference[::5]) < 0.02
    mostly_gold = np.array([1.0] * 700 + [3.0] * 100 + [4.0] * 200)
    assert population_stability_index(reference, mostly_gold) > 0.25


def test_missing_values_are_left_out_and_an_empty_side_is_not_judged():
    values = np.random.default_rng(3).normal(size=500)
    with_gaps = np.concatenate([values, [np.nan] * 100])
    assert population_stability_index(values, with_gaps) == pytest.approx(0.0)
    assert np.isnan(population_stability_index(values, [np.nan, np.nan]))
    assert np.isnan(population_stability_index([], values))


def test_a_constant_reference_still_shows_a_new_value():
    """Free plan: rank points are 0 in every training row, then real ones are served."""
    reference = np.zeros(500)
    assert population_stability_index(reference, np.zeros(100)) < 0.02
    assert population_stability_index(reference, np.full(100, 250.0)) > 0.25
    assert population_stability_index(reference, np.full(100, -250.0)) > 0.25


def test_a_discrete_value_outside_the_reference_is_not_folded_into_a_neighbour():
    reference = np.array([1.0, 2.0, 3.0, 4.0] * 100)
    shifted = np.array([1.0, 2.0, 3.0, 4.0] * 60 + [0.0] * 160)
    assert population_stability_index(reference, shifted) > 0.25


def test_the_noise_level_falls_with_the_sample_size():
    reference = np.random.default_rng(5).normal(size=2000)
    small, month, large = (noise_level(reference, n) for n in (50, 100, 1000))
    assert small > month > large
    # The mean of the index is about 9 * (1/n + 1/m) for ten bins; the 95th
    # percentile of a month's hundred matches sits above the 0.1 threshold.
    assert 0.1 < month < 0.25
    assert large < 0.05


def test_a_psi_within_the_noise_is_stable():
    rng = np.random.default_rng(6)
    reference, small = rng.normal(size=2000), rng.normal(size=40)
    psi = population_stability_index(reference, small)
    noise = noise_level(reference, len(small))
    assert psi > 0.1  # above the usual threshold through sampling alone
    assert drift_status(psi, MonitoringConfig(), noise) == STABLE


def test_a_value_never_seen_in_training_lands_in_an_outer_bin():
    reference = np.random.default_rng(4).uniform(0, 1, 1000)
    assert population_stability_index(reference, np.full(100, 50.0)) > 0.25


@pytest.mark.parametrize(
    ("psi", "status"),
    [(0.0, STABLE), (0.099, STABLE), (0.1, MODERATE), (0.249, MODERATE), (0.25, SIGNIFICANT)],
)
def test_drift_status_follows_the_thresholds(psi, status):
    assert drift_status(psi, MonitoringConfig()) == status


def test_drift_status_of_a_missing_index_is_not_judged():
    assert drift_status(float("nan"), MonitoringConfig()) == NOT_JUDGED


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
@pytest.fixture
def features():
    return pd.concat(
        [
            # Before the champion's last year: not part of the reference.
            feature_rows("2024-01-01", "2025-06-29", 300, seed=10),
            # The champion's last year of training rows: the reference.
            feature_rows("2025-07-01", "2026-06-29", 600, seed=11),
            # Played after training, before the window: in neither.
            feature_rows("2026-07-01", "2026-11-01", 200, seed=12),
            # The window: played in the last 28 days ...
            feature_rows("2026-11-04", "2026-11-30", 120, seed=13),
            # ... and scheduled within the horizon.
            feature_rows("2026-12-02", "2026-12-07", 30, seed=14, labelled=False),
            # Never closed by the provider, on an earlier day: not served.
            feature_rows("2026-11-20", "2026-11-21", 5, seed=15, labelled=False),
            # Beyond the horizon.
            feature_rows("2026-12-20", "2026-12-21", 5, seed=16, labelled=False),
        ],
        ignore_index=True,
    )


def scored_window(
    n: int, log_loss: float, start: str = "2026-11-05", version: str = "v7"
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [f"{version}-s{i}" for i in range(n)],
            "model_version": [version] * n,
            "played_at": pd.date_range(start, periods=n, freq="4h", tz="UTC"),
            "correct": [i % 4 != 0 for i in range(n)],
            "log_loss": [log_loss] * n,
            "provider_elo_prob": [0.6 if i % 2 else np.nan for i in range(n)],
            "provider_log_loss": [0.55 if i % 2 else np.nan for i in range(n)],
        }
    )


def test_reference_is_the_champions_last_year_and_now_is_the_window(config, features):
    report = build_report(predictor(config), features, pd.DataFrame(), config, now=NOW)
    assert report.reference_rows == 600
    assert report.reference_end <= TRAIN_END
    assert report.current_rows == 150
    assert report.scheduled_rows == 30
    assert report.judged
    assert list(report.drift["feature"]) == [*FEATURE_COLUMNS, PREDICTION]


def test_the_same_inputs_are_reported_stable(config, features):
    """150 rows against 600: sampling noise alone, which the noise level absorbs."""
    report = build_report(predictor(config), features, pd.DataFrame(), config, now=NOW)
    assert report.status == STABLE
    assert report.headline() == "Drift: none."
    assert (report.drift["noise"] > 0).all()
    assert report.to_markdown().startswith("**Drift: none.**")


def test_a_shifted_input_is_flagged_with_the_predictions_it_moves(config, features):
    window = features["played_at"] >= pd.Timestamp("2026-11-04", tz="UTC")
    features.loc[window, "elo_diff"] += 400.0
    report = build_report(predictor(config), features, pd.DataFrame(), config, now=NOW)
    assert report.status == SIGNIFICANT
    assert "elo_diff" in report.drifted(SIGNIFICANT)
    assert PREDICTION in report.drifted(SIGNIFICANT)
    assert report.headline().startswith("Drift: significant in elo_diff")
    assert report.metrics()["significant_drift"] >= 2


def test_too_few_rows_give_no_verdict(config, features):
    quiet = features.loc[features["played_at"] < pd.Timestamp("2026-11-10", tz="UTC")].copy()
    quiet.loc[quiet["played_at"] >= pd.Timestamp("2026-11-04", tz="UTC"), "elo_diff"] += 400
    report = build_report(predictor(config), quiet, pd.DataFrame(), config, now=NOW)
    assert not report.judged
    assert report.status == NOT_JUDGED
    assert report.drifted(SIGNIFICANT) == []
    assert "not judged" in report.headline()
    # The table keeps the numbers but claims no verdict for any row.
    assert set(report.drift["status"]) == {NOT_JUDGED}


def test_a_champion_without_a_training_end_is_compared_with_the_year_before(config, features):
    report = build_report(
        predictor(config, train_end=None), features, pd.DataFrame(), config, now=NOW
    )
    window_start = NOW.normalize() - pd.Timedelta(days=config.monitoring.window_days)
    assert report.reference_end < window_start
    assert report.reference_start > window_start - pd.Timedelta(days=366)
    assert report.judged


def test_an_older_champion_s_predictions_do_not_raise_an_alert(config, features):
    """After a promotion the window still holds the previous champion's predictions."""
    scored = pd.concat(
        [scored_window(80, 0.62, version="v6"), scored_window(10, 0.45)], ignore_index=True
    )
    report = build_report(
        predictor(config, metadata={"log_loss": 0.48}), features, scored, config, now=NOW
    )
    assert report.live["matches"] == 90
    assert report.live_champion["matches"] == 10
    assert not report.performance_alert
    assert "Champion v7 made 10 of these predictions" in report.to_markdown()


def test_live_record_counts_the_window_and_the_rated_matches(config, features):
    scored = pd.concat(
        [scored_window(60, 0.5), scored_window(10, 0.9, start="2026-08-01")], ignore_index=True
    )
    report = build_report(
        predictor(config, metadata={"log_loss": 0.48}), features, scored, config, now=NOW
    )
    assert report.live["matches"] == 60
    assert report.live["rated"] == 30
    assert report.live["log_loss"] == pytest.approx(0.5)
    assert report.live["provider_log_loss_rated"] == pytest.approx(0.55)
    assert report.expected_log_loss == pytest.approx(0.48)
    assert not report.performance_alert
    assert "60 matches scored" in report.to_markdown()


def test_live_log_loss_far_above_the_test_set_is_flagged(config, features):
    report = build_report(
        predictor(config, metadata={"log_loss": 0.48}),
        features,
        scored_window(60, 0.6),
        config,
        now=NOW,
    )
    assert report.performance_alert
    assert "**Performance: worse than on the test set**" in report.to_markdown()


def test_a_few_bad_matches_are_not_a_performance_alert(config, features):
    report = build_report(
        predictor(config, metadata={"log_loss": 0.48}),
        features,
        scored_window(10, 0.9),
        config,
        now=NOW,
    )
    assert not report.performance_alert


def test_an_empty_store_reports_without_crashing(config):
    empty = pd.DataFrame(columns=["played_at", *FEATURE_COLUMNS, TARGET_COLUMN])
    report = build_report(predictor(config), empty, pd.DataFrame(), config, now=NOW)
    assert report.status == NOT_JUDGED
    assert "no stored prediction has a result yet" in report.to_markdown()


# --------------------------------------------------------------------------- #
# The pipeline step, on a store filled by the real pipelines
# --------------------------------------------------------------------------- #
@pytest.fixture
def live_store():
    today = dt.datetime.now(dt.UTC).date()
    feature_pipeline.backfill(today - dt.timedelta(days=300), today - dt.timedelta(days=1))
    feature_pipeline.run()
    training_pipeline.run()
    inference_pipeline.run()


def test_monitor_command_prints_the_report(live_store):
    result = CliRunner().invoke(app, ["monitor", "--no-track"])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("**Drift:")
    assert "| elo_diff |" in result.output


def test_monitor_logs_a_run_and_registers_nothing(live_store, settings):
    registry_dir = Path(settings.local_registry_dir)
    models_before = sorted(registry_dir.glob("*/v*"))
    report = monitoring.run(track=True)

    runs = [json.loads(p.read_text()) for p in (registry_dir / "runs").glob("*.json")]
    logged = [r for r in runs if r["name"] == "monitoring"]
    assert len(logged) == 1
    assert logged[0]["tags"]["drift"] == report.status
    assert logged[0]["metrics"]["current_rows"] == report.current_rows
    assert "psi_elo_diff" in logged[0]["metrics"]
    assert sorted(registry_dir.glob("*/v*")) == models_before


def test_headline_can_name_the_inputs_for_a_reader(config, features):
    window = features["played_at"] >= pd.Timestamp("2026-11-04", tz="UTC")
    features.loc[window, "elo_diff"] += 400.0
    report = build_report(predictor(config), features, pd.DataFrame(), config, now=NOW)
    assert report.headline({"elo_diff": "In-house Elo"}).startswith(
        "Drift: significant in In-house Elo"
    )
