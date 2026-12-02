"""Prediction and serving.

A stub estimator stands in for the registered model so these tests cover the
feature plumbing and the API contract without needing a registry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from padel_predictor.common.features import FEATURE_COLUMNS, build_feature_frame
from padel_predictor.inference.predict import (
    Predictor,
    known_players,
    load_history,
)
from padel_predictor.training.registry import ModelHandle


class StubModel:
    """Predicts from ``elo_diff`` alone, so its output is easy to reason about."""

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        assert list(x.columns) == list(FEATURE_COLUMNS), "served the wrong feature order"
        p_a = 1.0 / (1.0 + np.exp(-x["elo_diff"].to_numpy() / 100.0))
        return np.column_stack([1.0 - p_a, p_a])


@pytest.fixture
def predictor(config) -> Predictor:
    handle = ModelHandle(
        model=StubModel(), name="padel-match-winner", version="7", alias="champion", run_id="r7"
    )
    return Predictor(handle, config)


@pytest.fixture
def history(raw_matches):
    from padel_predictor.common.schemas import normalise_raw_matches

    return normalise_raw_matches(raw_matches)


def test_predict_frame_adds_probability_and_provenance(predictor, history, config):
    features = build_feature_frame(history, config.features)
    out = predictor.predict_frame(features)

    assert out["probability_team_a"].between(0, 1).all()
    assert set(out["predicted_winner"]) <= {"A", "B"}
    assert (out["model_version"] == "7").all()
    # Every row records which model served it (editorial point E4).
    for column in ("model_name", "model_version", "model_run_id", "predicted_at"):
        assert column in out.columns


def test_predicted_winner_follows_the_probability(predictor, history, config):
    features = build_feature_frame(history, config.features)
    out = predictor.predict_frame(features)
    expected = np.where(out["probability_team_a"] >= 0.5, "A", "B")
    assert out["predicted_winner"].tolist() == list(expected)


def test_matchup_favours_the_stronger_pair(predictor, history):
    """P1/P2 won their earlier meetings, so they should be favoured over P3/P4."""
    strong = predictor.predict_matchup(history, ("P1", "P2"), ("P3", "P4"))
    weak = predictor.predict_matchup(history, ("P3", "P4"), ("P1", "P2"))

    assert strong.probability_team_a > 0.5
    assert strong.predicted_winner == "A"
    assert weak.probability_team_a < 0.5
    # Swapping the sides mirrors the probability.
    assert strong.probability_team_a == pytest.approx(1.0 - weak.probability_team_a, abs=1e-9)


class LopsidedModel:
    """Not symmetric: it favours side A, as a fitted tree ensemble can."""

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p_a = 1.0 / (1.0 + np.exp(-(x["elo_diff"].to_numpy() / 100.0 + 0.4)))
        return np.column_stack([1.0 - p_a, p_a])


@pytest.mark.parametrize(
    ("first", "second"),
    [(("P1", "P2"), ("P3", "P4")), (("P5", "P6"), ("P1", "P3")), (("P2", "P4"), ("P6", "P5"))],
)
def test_a_matchup_entered_either_way_round_gives_one_answer(config, history, first, second):
    """Pairs go on side A or B by hash, as in training, not by the order typed."""
    handle = ModelHandle(model=LopsidedModel(), name="m", version="1", alias="champion")
    predictor = Predictor(handle, config)
    forward = predictor.predict_matchup_row(history, first, second)
    backward = predictor.predict_matchup_row(history, second, first)

    assert forward["probability_team_a"] == pytest.approx(1.0 - backward["probability_team_a"])
    assert forward["elo_diff"] == pytest.approx(-backward["elo_diff"])
    assert [forward["team_a_player_1"], forward["team_a_player_2"]] == list(first)
    assert forward["predicted_winner"] != backward["predicted_winner"] or (
        forward["probability_team_a"] == pytest.approx(0.5)
    )


def test_the_builder_reproduces_a_scheduled_match_after_a_same_day_round(predictor, config):
    """The ad-hoc row must see the morning's finished round, as the fixture does."""
    from padel_predictor.common.schemas import normalise_raw_matches, orient_teams
    from tests.conftest import make_match

    rows = [
        make_match("old", "2026-03-01T10:00:00Z", ("P1", "P2"), ("P5", "P6"), "B"),
        make_match("r16", "2026-03-07T10:00:00Z", ("P1", "P2"), ("P3", "P4"), "A"),
        make_match("qf", "2026-03-07T18:00:00Z", ("P1", "P2"), ("P5", "P6"), None),
    ]
    frame = pd.DataFrame(rows)
    frame["round"] = ["F", "R16", "QF"]
    history = orient_teams(normalise_raw_matches(frame))
    scheduled = build_feature_frame(history, config.features).set_index("match_id").loc["qf"]

    team_a = (scheduled["team_a_player_1"], scheduled["team_a_player_2"])
    team_b = (scheduled["team_b_player_1"], scheduled["team_b_player_2"])
    row = predictor.predict_matchup_row(
        history, team_a, team_b, played_at=pd.Timestamp("2026-03-07T18:00:00Z")
    )
    assert row["elo_diff"] == pytest.approx(scheduled["elo_diff"])
    assert row["form_diff"] == pytest.approx(scheduled["form_diff"])


def test_matchup_reports_the_model_version(predictor, history):
    prediction = predictor.predict_matchup(history, ("P1", "P2"), ("P3", "P4"))
    assert prediction.model_version == "7"
    assert prediction.as_dict()["probability_team_a"] == prediction.probability_team_a


def test_matchup_does_not_mutate_the_history(predictor, history):
    before = len(history)
    predictor.predict_matchup(history, ("P1", "P2"), ("P3", "P4"))
    assert len(history) == before


def test_unknown_players_are_accepted_as_newcomers(predictor, history):
    """A player with no history gets the default rating rather than an error."""
    prediction = predictor.predict_matchup(history, ("Newcomer 1", "Newcomer 2"), ("P3", "P4"))
    assert 0.0 <= prediction.probability_team_a <= 1.0


def test_predict_upcoming_respects_the_horizon(predictor, config):
    from padel_predictor.common.schemas import normalise_raw_matches
    from tests.conftest import make_match

    now = pd.Timestamp.now(tz="UTC")
    records = [
        make_match("past", str(now - pd.Timedelta(days=3)), ("P1", "P2"), ("P3", "P4"), "A"),
        make_match("soon", str(now + pd.Timedelta(days=2)), ("P1", "P2"), ("P3", "P4"), None),
        make_match("later", str(now + pd.Timedelta(days=90)), ("P1", "P2"), ("P3", "P4"), None),
    ]
    frame = normalise_raw_matches(pd.DataFrame(records))

    out = predictor.predict_upcoming(frame, horizon_days=7, now=now)
    assert out["match_id"].tolist() == ["soon"]


def test_stale_unlabelled_matches_are_not_upcoming_but_today_s_are(predictor):
    """A match the provider never closed is not a fixture; today's undated one is."""
    from padel_predictor.common.schemas import normalise_raw_matches
    from tests.conftest import make_match

    now = pd.Timestamp("2026-11-05T14:00Z")
    records = [
        make_match("stale", "2025-06-01T10:00Z", ("P1", "P2"), ("P3", "P4"), None),
        make_match("yesterday", "2026-11-04T18:00Z", ("P1", "P2"), ("P3", "P4"), None),
        make_match("today-undated", "2026-11-05T00:00Z", ("P1", "P2"), ("P3", "P4"), None),
        make_match("tomorrow", "2026-11-06T09:00Z", ("P1", "P2"), ("P3", "P4"), None),
    ]
    frame = normalise_raw_matches(pd.DataFrame(records))

    out = predictor.predict_upcoming(frame, horizon_days=7, now=now)
    assert sorted(out["match_id"]) == ["today-undated", "tomorrow"]


def test_known_players_are_sorted_and_unique(history):
    players = known_players(history)
    assert players == sorted(set(players))
    assert "P1" in players


def test_load_history_without_a_store_fails_loudly(settings):
    with pytest.raises(RuntimeError, match="no raw matches"):
        load_history(settings)
