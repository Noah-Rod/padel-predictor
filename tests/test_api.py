"""The serving API contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from padel_predictor.common.features import FEATURE_COLUMNS
from padel_predictor.common.schemas import normalise_raw_matches
from padel_predictor.inference import api
from padel_predictor.inference.predict import Predictor
from padel_predictor.training.registry import ModelHandle


class StubModel:
    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p_a = 1.0 / (1.0 + np.exp(-x["elo_diff"].to_numpy() / 100.0))
        return np.column_stack([1.0 - p_a, p_a])


@pytest.fixture
def client(config, raw_matches, monkeypatch):
    handle = ModelHandle(
        model=StubModel(), name="padel-match-winner", version="3", alias="champion"
    )
    monkeypatch.setattr(api._State, "predictor", Predictor(handle, config))
    monkeypatch.setattr(api._State, "history", normalise_raw_matches(raw_matches))
    monkeypatch.setattr(api._State, "error", None)
    monkeypatch.setattr(api._State, "load", classmethod(lambda cls: None))
    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def unready_client(monkeypatch):
    monkeypatch.setattr(api._State, "predictor", None)
    monkeypatch.setattr(api._State, "history", None)
    monkeypatch.setattr(api._State, "error", "no model registered")
    monkeypatch.setattr(api._State, "load", classmethod(lambda cls: None))
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_reports_the_deployed_model_version(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "3"


def test_health_reports_the_deployed_build(client, monkeypatch):
    """The commit baked into the image tells which code serves the model."""
    monkeypatch.setenv("PADEL_GIT_SHA", "0123456789abcdef0123456789abcdef01234567")
    body = client.get("/health").json()
    assert body["git_sha"] == "0123456789abcdef0123456789abcdef01234567"
    assert body["app_version"] == api.app.version


def test_health_reports_an_unknown_build_outside_the_image(client, monkeypatch):
    monkeypatch.delenv("PADEL_GIT_SHA", raising=False)
    assert client.get("/health").json()["git_sha"] == "unknown"


def test_health_is_degraded_but_answering_without_a_model(unready_client):
    """Observability first: an unready service must still explain itself."""
    response = unready_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["detail"] == "no model registered"


def test_prediction_endpoints_return_503_without_a_model(unready_client):
    assert unready_client.get("/upcoming").status_code == 503
    assert (
        unready_client.post(
            "/predict", json={"team_a": ["a", "b"], "team_b": ["c", "d"]}
        ).status_code
        == 503
    )


def test_predict_returns_a_probability_and_provenance(client):
    body = client.post("/predict", json={"team_a": ["P1", "P2"], "team_b": ["P3", "P4"]}).json()
    assert 0.0 <= body["probability_team_a"] <= 1.0
    assert body["predicted_winner"] in {"A", "B"}
    assert body["model_version"] == "3"


def test_predict_rejects_a_team_that_is_not_a_pair(client):
    response = client.post("/predict", json={"team_a": ["only-one"], "team_b": ["c", "d"]})
    assert response.status_code == 422


def test_predict_rejects_blank_player_names(client):
    response = client.post("/predict", json={"team_a": ["P1", "  "], "team_b": ["P3", "P4"]})
    assert response.status_code == 422


def test_players_endpoint_lists_the_history(client):
    players = client.get("/players").json()["players"]
    assert "P1" in players


def test_upcoming_returns_an_empty_list_when_nothing_is_scheduled(client):
    """The fixture history is fully played, so there is nothing to predict."""
    body = client.get("/upcoming").json()
    assert body["count"] == 0
    assert body["matches"] == []


def test_feature_order_is_the_contract():
    """The API and the model agree on feature order via one shared constant."""
    assert FEATURE_COLUMNS[0] == "elo_diff"
    assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS)


def test_reload_reads_the_champion_again(client, monkeypatch):
    calls = []
    monkeypatch.setattr(api._State, "loaded_at", None)
    monkeypatch.setattr(api._State, "load", classmethod(lambda cls: calls.append(1)))
    response = client.post("/reload")
    assert response.status_code == 200
    assert calls == [1]
    assert response.json()["model_version"] == "3"


def test_reload_is_refused_right_after_a_load(client, monkeypatch):
    """The API is public: a stream of reloads must not hammer the registry."""
    import time

    calls = []
    monkeypatch.setattr(api._State, "loaded_at", time.monotonic())
    monkeypatch.setattr(api._State, "load", classmethod(lambda cls: calls.append(1)))
    response = client.post("/reload")
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0
    assert calls == []


def test_the_api_listens_on_the_port_cloud_run_gives_it(monkeypatch):
    from padel_predictor.common.config import Settings

    monkeypatch.delenv("PADEL_API_PORT", raising=False)
    monkeypatch.setenv("PORT", "8080")
    assert Settings().api_port == 8080
    monkeypatch.setenv("PADEL_API_PORT", "9000")
    assert Settings().api_port == 9000


def test_ui_command_runs_the_page_on_the_given_port():
    from pathlib import Path

    from padel_predictor.cli import ui_command

    command = ui_command(8080)
    assert command[1:4] == ["-m", "streamlit", "run"]
    # as_posix: the path has backslashes on Windows.
    assert Path(command[4]).as_posix().endswith("ui/app.py") and Path(command[4]).is_file()
    assert command[command.index("--server.port") + 1] == "8080"
    assert command[command.index("--server.address") + 1] == "0.0.0.0"


class _HopsworksDown(Exception):
    """Like hopsworks' RestAPIError: a plain Exception, not a RuntimeError."""


#: The real loader; the client fixture replaces it with a no-op.
_REAL_LOAD = api._State.load.__func__


def test_an_unreadable_feature_store_leaves_the_api_answering(monkeypatch):
    def down(*args, **kwargs):
        raise _HopsworksDown("Metadata operation error")

    monkeypatch.setattr(api._State, "predictor", None)
    monkeypatch.setattr(api._State, "history", None)
    monkeypatch.setattr(api._State, "error", None)
    monkeypatch.setattr(api.Predictor, "load", down)
    api._State.load()
    body = api.health()
    assert body["status"] == "degraded"
    assert "Metadata operation error" in body["detail"]


def test_a_failed_reload_keeps_the_model_that_is_serving(client, monkeypatch):
    def down(*args, **kwargs):
        raise _HopsworksDown("Metadata operation error")

    monkeypatch.setattr(api.Predictor, "load", down)
    monkeypatch.setattr(api._State, "load", classmethod(_REAL_LOAD))
    monkeypatch.setattr(api._State, "loaded_at", None)
    body = client.post("/reload").json()
    assert body["status"] == "ok"
    assert body["model_version"] == "3"
    assert "reload failed, still serving 3" in body["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"team_a": ["P1", "P2"], "team_b": ["P2", "P3"]},
        {"team_a": ["P1", "P1"], "team_b": ["P3", "P4"]},
        {"team_a": ["P1", "P2"], "team_b": ["P3", "P4"], "tier": "p3"},
    ],
    ids=["player on both teams", "player twice in a pair", "unknown tier"],
)
def test_predict_rejects_a_matchup_that_cannot_be_played(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_predict_accepts_a_tier_in_any_case(client):
    body = {"team_a": ["P1", "P2"], "team_b": ["P3", "P4"], "tier": "Major"}
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    assert response.json()["tier"] == "major"
