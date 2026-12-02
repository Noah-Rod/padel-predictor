"""FastAPI serving layer.

Exposes the champion model over HTTP for the UI and any other consumer. The
model and the match history are loaded once at startup and refreshed through
``POST /reload``, so a newly promoted model can be picked up without a restart.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from padel_predictor import __version__, build_info
from padel_predictor.common.config import get_pipeline_config, get_settings
from padel_predictor.common.logging import get_logger
from padel_predictor.inference.predict import (
    Predictor,
    known_players,
    load_history,
)

logger = get_logger(__name__)

#: ``POST /reload`` re-reads the registry and the whole store. The API is public
#: on Cloud Run, so a reload is refused within this many seconds of the last one.
RELOAD_MIN_INTERVAL_SECONDS = 60.0


class _State:
    """Process-wide model and history, refreshable at runtime."""

    predictor: Predictor | None = None
    history: pd.DataFrame | None = None
    error: str | None = None
    #: ``time.monotonic()`` of the last load attempt, successful or not.
    loaded_at: float | None = None

    @classmethod
    def load(cls) -> None:
        """Read the champion and the history; never raise.

        Any failure is caught, not only the expected ones: the Hopsworks client
        raises plain exceptions for an outage or an expired key, and one of
        those escaping at startup would crash-loop the service with no /health
        to say why. A failed reload keeps the model that is already serving.
        """
        cls.loaded_at = time.monotonic()
        try:
            predictor = Predictor.load(get_settings(), get_pipeline_config())
            history = load_history(get_settings())
        except Exception as exc:  # noqa: BLE001 -- see the docstring
            reason = str(exc) or type(exc).__name__
            if cls.predictor is not None and cls.history is not None:
                cls.error = f"reload failed, still serving {cls.predictor.model_version}: {reason}"
                logger.exception("reload failed; keeping model %s", cls.predictor.model_version)
                return
            # Start anyway: /health must be able to report *why* the app is not ready.
            cls.predictor, cls.history, cls.error = None, None, reason
            logger.exception("api started without a model")
            return
        cls.predictor, cls.history, cls.error = predictor, history, None
        logger.info("api ready with model version %s", predictor.model_version)

    @classmethod
    def require(cls) -> tuple[Predictor, pd.DataFrame]:
        if cls.predictor is None or cls.history is None:
            raise HTTPException(status_code=503, detail=cls.error or "model not loaded")
        return cls.predictor, cls.history


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001 -- FastAPI passes the app
    _State.load()
    yield


app = FastAPI(
    title="Padel Predictor",
    description="Predicts the winner of a professional padel match.",
    version=__version__,
    lifespan=lifespan,
)


class MatchupRequest(BaseModel):
    """Two teams of two players each."""

    team_a: list[str] = Field(min_length=2, max_length=2)
    team_b: list[str] = Field(min_length=2, max_length=2)
    tier: str = "p1"

    @field_validator("team_a", "team_b")
    @classmethod
    def _non_empty(cls, players: list[str]) -> list[str]:
        cleaned = [p.strip() for p in players]
        if any(not p for p in cleaned):
            raise ValueError("player names must not be empty")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("a pair needs two different players")
        return cleaned

    @field_validator("tier")
    @classmethod
    def _known_tier(cls, tier: str) -> str:
        # An unknown tier would be encoded as level 0, which no training row has.
        known = get_pipeline_config().features.tier_levels
        key = tier.strip().lower()
        if known and key not in known:
            raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(known)}")
        return key

    @model_validator(mode="after")
    def _two_different_pairs(self) -> MatchupRequest:
        both = sorted(set(self.team_a) & set(self.team_b))
        if both:
            raise ValueError(f"{', '.join(both)} cannot play on both teams")
        return self


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and readiness: which build is deployed and which model it serves."""
    ready = _State.predictor is not None
    build = build_info()
    train_end = _State.predictor.handle.train_end if ready else None
    return {
        "status": "ok" if ready else "degraded",
        "app_version": build["version"],
        "git_sha": build["git_sha"],
        "model_loaded": ready,
        "model_name": _State.predictor.handle.name if ready else None,
        "model_version": _State.predictor.model_version if ready else None,
        "model_trained_to": None if train_end is None else train_end.isoformat(),
        "matches_in_history": 0 if _State.history is None else len(_State.history),
        "detail": _State.error,
    }


@app.get("/players")
def players() -> dict[str, Any]:
    """Players present in the match history, for populating the UI."""
    _, history = _State.require()
    return {"players": known_players(history)}


@app.get("/upcoming")
def upcoming() -> dict[str, Any]:
    """Predictions for the scheduled matches inside the configured horizon."""
    predictor, history = _State.require()
    frame = predictor.predict_upcoming(history)
    columns = [
        "match_id",
        "played_at",
        "tournament",
        "tier",
        "round",
        "team_a_player_1",
        "team_a_player_2",
        "team_b_player_1",
        "team_b_player_2",
        "probability_team_a",
        "predicted_winner",
        "model_version",
    ]
    records = frame[columns].assign(played_at=frame["played_at"].astype(str)).to_dict("records")
    return {"count": len(records), "model_version": predictor.model_version, "matches": records}


@app.post("/predict")
def predict(request: MatchupRequest) -> dict[str, Any]:
    """Predict an arbitrary matchup."""
    predictor, history = _State.require()
    prediction = predictor.predict_matchup(
        history=history,
        team_a=(request.team_a[0], request.team_a[1]),
        team_b=(request.team_b[0], request.team_b[1]),
        tier=request.tier,
    )
    return prediction.as_dict()


@app.post("/reload")
def reload_model() -> dict[str, Any]:
    """Re-read the champion model and the match history, at most once a minute."""
    if _State.loaded_at is not None:
        wait = RELOAD_MIN_INTERVAL_SECONDS - (time.monotonic() - _State.loaded_at)
        if wait > 0:
            raise HTTPException(
                status_code=429,
                detail=f"the model was loaded less than {RELOAD_MIN_INTERVAL_SECONDS:.0f} s ago",
                headers={"Retry-After": str(int(wait) + 1)},
            )
    _State.load()
    return health()


def main() -> None:
    """Entrypoint used by the Docker image and ``padel serve``."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "padel_predictor.inference.api:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level="info",
    )


if __name__ == "__main__":  # pragma: no cover
    main()
