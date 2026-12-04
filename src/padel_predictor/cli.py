"""Command line entrypoint.

One command per FTI pipeline, so a scheduled workflow, a Docker container and a
developer all start the same code the same way::

    padel feature-pipeline
    padel backfill --start 2026-01-01 --end 2026-09-01
    padel data-report
    padel training-pipeline
    padel ablation
    padel training-window
    padel elo-k
    padel ranking-lag
    padel inference-pipeline
    padel monitor
    padel matchup --team-a "Player 01,Player 02" --team-b "Player 03,Player 04"
    padel serve
    padel ui
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

import typer

from padel_predictor.common.logging import get_logger, setup_logging

app = typer.Typer(
    help="Padel Predictor: feature, training and inference pipelines.",
    no_args_is_help=True,
    add_completion=False,
)
logger = get_logger(__name__)


def _parse_team(value: str) -> tuple[str, str]:
    players = [p.strip() for p in value.split(",") if p.strip()]
    if len(players) != 2:
        raise typer.BadParameter(f"expected two comma-separated players, got {value!r}")
    return players[0], players[1]


@app.callback()
def main() -> None:
    """Configure logging before any subcommand runs."""
    setup_logging()


@app.command("feature-pipeline")
def feature_pipeline(
    lookback_days: int | None = typer.Option(
        None, help="Days of history to fetch. Defaults to config/settings.yaml."
    ),
    horizon_days: int | None = typer.Option(
        None, help="Days of upcoming fixtures to fetch. Defaults to config/settings.yaml."
    ),
) -> None:
    """Ingest recent matches and rebuild the feature store."""
    from padel_predictor.features import pipeline

    result = pipeline.run(lookback_days=lookback_days, horizon_days=horizon_days)
    typer.echo(result.summary())


@app.command("backfill")
def backfill(
    start: str = typer.Option(..., help="First day to load, YYYY-MM-DD."),
    end: str = typer.Option(..., help="Last day to load, YYYY-MM-DD."),
    chunk_days: int = typer.Option(30, help="Days per request to the live source."),
) -> None:
    """Load a historical date range into the feature store."""
    from padel_predictor.features import pipeline

    result = pipeline.backfill(
        start=dt.date.fromisoformat(start),
        end=dt.date.fromisoformat(end),
        chunk_days=chunk_days,
    )
    typer.echo(result.summary())


@app.command("data-report")
def data_report() -> None:
    """Counts per season and tier, and the baselines on the out-of-time test set."""
    from padel_predictor.features.report import build_report

    typer.echo(build_report().to_markdown())


@app.command("training-pipeline")
def training_pipeline(
    register: bool = typer.Option(
        True, "--register/--no-register", help="Log the run and promote the model if it is better."
    ),
) -> None:
    """Train a model, evaluate it against the champion, promote it if better."""
    from padel_predictor.training import pipeline

    result = pipeline.run(register=register)
    typer.echo(result.summary())


@app.command("ablation")
def ablation(
    track: bool = typer.Option(
        True, "--track/--no-track", help="Log every variant as a run (never as a model)."
    ),
) -> None:
    """Retrain without each feature in training.ablation.drop and compare the variants."""
    from padel_predictor.training import experiments

    typer.echo(experiments.run_ablation(track=track).to_markdown())


@app.command("training-window")
def training_window(
    track: bool = typer.Option(
        True, "--track/--no-track", help="Log every variant as a run (never as a model)."
    ),
) -> None:
    """Fit only on the last N months before the test set, for each N in training_window.months."""
    from padel_predictor.training import experiments

    typer.echo(experiments.run_training_window(track=track).to_markdown())


@app.command("elo-k")
def elo_k(
    track: bool = typer.Option(
        True, "--track/--no-track", help="Log every variant as a run (never as a model)."
    ),
) -> None:
    """Rebuild the features with each K-factor in elo_k.factors and compare the variants."""
    from padel_predictor.training import experiments

    typer.echo(experiments.run_elo_k(track=track).to_markdown())


@app.command("ranking-lag")
def ranking_lag(
    track: bool = typer.Option(
        True, "--track/--no-track", help="Log every variant as a run (never as a model)."
    ),
) -> None:
    """Rebuild the features with each publication lag in ranking_lag.days and compare them."""
    from padel_predictor.training import experiments

    typer.echo(experiments.run_ranking_lag(track=track).to_markdown())


@app.command("inference-pipeline")
def inference_pipeline() -> None:
    """Predict every upcoming match and store the predictions."""
    from padel_predictor.inference import pipeline

    result = pipeline.run()
    typer.echo(result.summary())


@app.command("monitor")
def monitor(
    track: bool = typer.Option(
        True, "--track/--no-track", help="Log the report as a monitoring run (never as a model)."
    ),
) -> None:
    """Feature and prediction drift against the champion's training rows, and its live record."""
    from padel_predictor.inference import monitoring

    typer.echo(monitoring.run(track=track).to_markdown())


@app.command("matchup")
def matchup(
    team_a: str = typer.Option(..., help='Two players, comma separated: "Name 1,Name 2".'),
    team_b: str = typer.Option(..., help='Two players, comma separated: "Name 3,Name 4".'),
    tier: str = typer.Option("p1", help="Tour tier: major, p1, p2 or challenger."),
) -> None:
    """Predict a single, possibly hypothetical, matchup."""
    from padel_predictor.inference.predict import Predictor, load_history

    predictor = Predictor.load()
    prediction = predictor.predict_matchup(
        history=load_history(),
        team_a=_parse_team(team_a),
        team_b=_parse_team(team_b),
        tier=tier,
    )
    typer.echo(
        f"{prediction.team_a} vs {prediction.team_b}\n"
        f"  P(team A wins) = {prediction.probability_team_a:.3f}\n"
        f"  predicted winner: team {prediction.predicted_winner}\n"
        f"  model: {prediction.model_name}:{prediction.model_version}"
    )


@app.command("serve")
def serve() -> None:
    """Run the prediction API (on PADEL_API_PORT, else PORT, else 8000)."""
    from padel_predictor.inference.api import main as serve_api

    serve_api()


def ui_script() -> Path:
    """``ui/app.py``: next to the working directory (the image), else in the repository."""
    from padel_predictor.common.config import REPO_ROOT

    candidates = [Path.cwd() / "ui" / "app.py", REPO_ROOT / "ui" / "app.py"]
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        raise typer.BadParameter(f"ui/app.py not found in {[str(c) for c in candidates]}")
    return found


def ui_command(port: int) -> list[str]:
    """The Streamlit command line ``padel ui`` replaces itself with."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ui_script()),
        "--server.port",
        str(port),
        "--server.address",
        "0.0.0.0",
        "--server.headless",
        "true",
    ]


@app.command("ui")
def ui(
    port: int | None = typer.Option(None, help="Port to listen on. Defaults to PORT, else 8501."),
) -> None:
    """Run the Streamlit front end.

    One entrypoint for every host: Docker Compose, Cloud Run (which sets PORT)
    and a local clone. The process is replaced by Streamlit's, so a stop
    signal from the platform reaches it directly.
    """
    command = ui_command(port or int(os.getenv("PORT", "8501")))
    os.execv(command[0], command)


if __name__ == "__main__":  # pragma: no cover
    app()
