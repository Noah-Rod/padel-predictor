"""Feature store access.

Everything else in the codebase goes through this module. The backend is chosen
by the scheme of ``PADEL_FEATURE_STORE_URI``:

``hopsworks://<project>``
    The production feature store. Each dataset is a Hopsworks feature group
    with a primary key and an event time; writes are upserts on the primary
    key, so re-ingesting a match replaces its row instead of duplicating it.
    Hosted, so the data survives between GitHub Actions runs, which start
    with an empty disk every time.
anything else (a local path, ``gs://``, ``s3://``)
    Versioned Parquet snapshots, for offline development, the tests and a
    fresh clone without credentials.

Feature groups (all version 1):

===============  =========================  ==============
dataset          primary key                event time
===============  =========================  ==============
raw_matches      match_id                   played_at
raw_rankings     player, snapshot_date      published_at
features         match_id                   played_at
predictions      match_id, run_date         predicted_at
===============  =========================  ==============

Parquet layout::

    <base>/raw_matches/ingest_date=YYYY-MM-DD/matches.parquet
    <base>/raw_rankings/ingest_date=YYYY-MM-DD/rankings.parquet
    <base>/features/ingest_date=YYYY-MM-DD/features.parquet
    <base>/predictions/run_date=YYYY-MM-DD/predictions.parquet

Each run writes a dated snapshot, so any past state of the store can be
reproduced. Two writes on the same date share a snapshot: matches, rankings and
predictions are upserted on their primary key, the features are replaced.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

from padel_predictor.common.logging import get_logger

logger = get_logger(__name__)
T = TypeVar("T")

HOPSWORKS_SCHEME = "hopsworks://"

RAW_MATCHES = "raw_matches"
RAW_RANKINGS = "raw_rankings"
FEATURES = "features"
PREDICTIONS = "predictions"

_DATASET_FILENAMES = {
    RAW_MATCHES: "matches.parquet",
    RAW_RANKINGS: "rankings.parquet",
    FEATURES: "features.parquet",
    PREDICTIONS: "predictions.parquet",
}
_PARTITION_KEYS = {
    RAW_MATCHES: "ingest_date",
    RAW_RANKINGS: "ingest_date",
    FEATURES: "ingest_date",
    PREDICTIONS: "run_date",
}


def is_hopsworks(uri: str) -> bool:
    """True when the feature store is a Hopsworks project."""
    return uri.startswith(HOPSWORKS_SCHEME)


def is_remote(uri: str) -> bool:
    """True for object-storage URIs, which pandas reads through fsspec."""
    return "://" in uri and not uri.startswith("file://") and not is_hopsworks(uri)


def _strip_scheme(uri: str) -> str:
    return uri[len("file://") :] if uri.startswith("file://") else uri


def join_uri(base: str, *parts: str) -> str:
    """Join URI segments without mangling the ``scheme://`` prefix."""
    cleaned = [str(p).strip("/") for p in parts if str(p).strip("/")]
    if is_remote(base):
        return "/".join([base.rstrip("/"), *cleaned])
    return str(Path(_strip_scheme(base)).joinpath(*cleaned))


def snapshot_uri(base_uri: str, dataset: str, snapshot_date: dt.date) -> str:
    """URI of one dated snapshot file of ``dataset``."""
    key = _PARTITION_KEYS[dataset]
    return join_uri(
        base_uri, dataset, f"{key}={snapshot_date.isoformat()}", _DATASET_FILENAMES[dataset]
    )


def write_snapshot(
    df: pd.DataFrame,
    base_uri: str,
    dataset: str,
    snapshot_date: dt.date | None = None,
) -> str:
    """Write ``df`` as the dated snapshot and return the URI written to.

    A second write on the same date follows the Hopsworks contract: the
    appended datasets are upserted on their primary key, so a backfill chunk
    that ends today and the daily run of the same day both keep their rows.
    The features are a full rebuild and replace that day's snapshot.
    """
    snapshot_date = snapshot_date or dt.datetime.now(dt.UTC).date()
    if is_hopsworks(base_uri):
        return _hopsworks_write(df, base_uri, dataset, snapshot_date)
    target = snapshot_uri(base_uri, dataset, snapshot_date)
    if not is_remote(base_uri):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    if dataset in _UPSERTED:
        df = _upsert_into_snapshot(df, target, dataset)
    df.to_parquet(target, index=False)
    logger.info("wrote %d rows to %s", len(df), target)
    return target


#: Datasets a run appends to. The features are rebuilt from scratch every run.
_UPSERTED = frozenset({RAW_MATCHES, RAW_RANKINGS, PREDICTIONS})


def _upsert_into_snapshot(df: pd.DataFrame, target: str, dataset: str) -> pd.DataFrame:
    """``df`` merged into the snapshot already at ``target``, newest row per key."""
    try:
        stored = pd.read_parquet(target)
    except (FileNotFoundError, OSError):
        return df
    if stored.empty:
        return df
    if df.empty:
        return stored
    # The partition already is the run date, the rest of the primary key remains.
    key = [c for c in FEATURE_GROUPS[dataset].primary_key if c != _PARTITION_KEYS[dataset]]
    merged = pd.concat([stored, df], ignore_index=True)
    return merged.drop_duplicates(subset=key, keep="last", ignore_index=True)


def _local_snapshot_files(base_uri: str, dataset: str) -> list[Path]:
    root = Path(_strip_scheme(base_uri)) / dataset
    if not root.is_dir():
        return []
    return sorted(root.glob(f"*/{_DATASET_FILENAMES[dataset]}"))


def _remote_snapshot_files(base_uri: str, dataset: str) -> list[str]:
    """Every snapshot file of ``dataset`` on object storage, oldest first.

    pandas does not expand a glob in a remote path, so the files are listed
    through fsspec, which pandas reads them with. The partitions are named by
    date, so their sorted order is their age.
    """
    import fsspec

    pattern = join_uri(base_uri, dataset, "*", _DATASET_FILENAMES[dataset])
    try:
        fs, _ = fsspec.core.url_to_fs(pattern)
        return [fs.unstrip_protocol(path) for path in sorted(fs.glob(pattern))]
    except (FileNotFoundError, OSError):
        return []


def read_dataset(base_uri: str, dataset: str) -> pd.DataFrame:
    """Read every snapshot of ``dataset`` and concatenate them.

    Returns an empty frame when the dataset does not exist yet, so a first run
    on an empty store behaves the same as any other run.
    """
    if is_hopsworks(base_uri):
        return _hopsworks_read(base_uri, dataset)
    files = (
        _remote_snapshot_files(base_uri, dataset)
        if is_remote(base_uri)
        else _local_snapshot_files(base_uri, dataset)
    )
    if not files:
        logger.warning("no snapshots found for %s under %s", dataset, base_uri)
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def read_latest_snapshot(base_uri: str, dataset: str) -> pd.DataFrame:
    """Read only the most recent snapshot of ``dataset``.

    On Hopsworks the feature group *is* the latest state: every run upserts on
    the primary key.
    """
    if is_hopsworks(base_uri):
        return _hopsworks_read(base_uri, dataset)
    files = (
        _remote_snapshot_files(base_uri, dataset)
        if is_remote(base_uri)
        else _local_snapshot_files(base_uri, dataset)
    )
    if not files:
        logger.warning("no snapshots found for %s under %s", dataset, base_uri)
        return pd.DataFrame()
    return pd.read_parquet(files[-1])


# --------------------------------------------------------------------------- #
# Hopsworks
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeatureGroupSpec:
    name: str
    primary_key: tuple[str, ...]
    event_time: str
    description: str
    # v1 groups were created as Kafka-streamed groups, whose upload needs a
    # keystore pyjks cannot decrypt; v2 groups are DELTA and written directly.
    version: int = 2


FEATURE_GROUPS: dict[str, FeatureGroupSpec] = {
    RAW_MATCHES: FeatureGroupSpec(
        "raw_matches", ("match_id",), "played_at", "Matches as ingested, newest record per match"
    ),
    RAW_RANKINGS: FeatureGroupSpec(
        "raw_rankings",
        ("player", "snapshot_date"),
        "published_at",
        "Weekly ranking snapshots per player; joined on published_at",
    ),
    FEATURES: FeatureGroupSpec(
        "match_features",
        ("match_id",),
        "played_at",
        "Model-ready feature rows from common/features.py",
    ),
    PREDICTIONS: FeatureGroupSpec(
        "predictions",
        ("match_id", "run_date"),
        "predicted_at",
        "Daily predictions with the model version that served them",
    ),
}


def hopsworks_project_name(uri: str) -> str:
    """``hopsworks://padel_predictor`` -> ``padel_predictor``."""
    name = uri[len(HOPSWORKS_SCHEME) :].strip("/")
    if not name or "/" in name:
        raise ValueError(f"expected hopsworks://<project>, got {uri!r}")
    return name


#: Waits before each retry of a Hopsworks call that lost its connection.
HOPSWORKS_RETRY_DELAYS: tuple[float, ...] = (5.0, 20.0, 60.0)
_sleep = time.sleep


def _transient_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = [ConnectionError, TimeoutError]
    try:
        import requests

        types += [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
    except ModuleNotFoundError:  # pragma: no cover -- requests ships with hopsworks
        pass
    try:
        # Reads go through the Hopsworks Query Service over Arrow Flight, which
        # times out now and then under load ("Deadline Exceeded").
        from pyarrow import flight

        types += [flight.FlightTimedOutError, flight.FlightUnavailableError]
    except ImportError:  # pragma: no cover -- a pyarrow build without Flight
        pass
    return tuple(types)


def _is_transient(exc: BaseException) -> bool:
    """A dropped connection or a backend hiccup, as opposed to an error in the request.

    hsfs wraps the errors of its transports in its own ``FeatureStoreException``,
    so the whole chain of causes is checked, not only the outer exception.
    """
    types = _transient_types()
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, types):
            return True
        # A Delta merge that loses a read from the store's HDFS fails before it
        # commits, so the upsert can run again. Other Delta errors (a schema
        # mismatch) are matched out by the message.
        if type(current).__name__ == "DeltaError" and "ObjectStore error" in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def _with_reconnect(action: str, call: Callable[[], T]) -> T:
    """Run a Hopsworks call; on a dropped connection, log in again and retry.

    A backfill holds one session for over an hour, and the hosted app closes
    idle or long-lived TLS connections. Inserts are upserts on the primary key,
    so repeating one that may have half-arrived is safe.
    """
    for attempt, delay in enumerate((*HOPSWORKS_RETRY_DELAYS, None), start=1):
        try:
            return call()
        except Exception as exc:
            if delay is None or not _is_transient(exc):
                raise
            logger.warning(
                "%s lost the Hopsworks connection (%s); new login in %.0fs, attempt %d",
                action,
                type(exc).__name__,
                delay,
                attempt + 1,
            )
            _sleep(delay)
            clear = getattr(_feature_store, "cache_clear", None)
            if clear is not None:
                clear()
    raise AssertionError("unreachable")  # pragma: no cover


@lru_cache(maxsize=4)
def _feature_store(project: str) -> Any:
    """Log in once per process and return the project's feature store."""
    try:
        import hopsworks
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "hopsworks:// needs the optional dependency: uv sync --extra hopsworks"
        ) from exc

    from padel_predictor.common.config import get_settings

    settings = get_settings()
    key = settings.hopsworks_api_key.get_secret_value()
    if not key:
        raise RuntimeError("HOPSWORKS_API_KEY is not set; see .env.example")
    # An empty HOPSWORKS_HOST (as an unset Actions variable arrives) must mean
    # the hosted app: hopsworks.login reads the empty variable instead of its default.
    from hopsworks_common.constants import HOSTS

    login = hopsworks.login(
        host=settings.hopsworks_host or HOSTS.SAAS_HOST, project=project, api_key_value=key
    )
    return login.get_feature_store()


def to_hopsworks_frame(df: pd.DataFrame, dataset: str, snapshot_date: dt.date) -> pd.DataFrame:
    """Coerce a frame to types every Hopsworks engine accepts.

    Nullable pandas extension types become plain floats and objects, and the
    predictions get the ``run_date`` that completes their primary key.
    """
    out = df.copy()
    if dataset == PREDICTIONS:
        out["run_date"] = snapshot_date.isoformat()
    for column in out.columns:
        dtype = out[column].dtype
        if isinstance(dtype, pd.Int64Dtype | pd.Float64Dtype):
            out[column] = out[column].astype("float64")
        elif isinstance(dtype, pd.StringDtype):
            out[column] = out[column].astype(object)
    return out


def _hopsworks_write(df: pd.DataFrame, base_uri: str, dataset: str, snapshot_date: dt.date) -> str:
    spec = FEATURE_GROUPS[dataset]
    target = f"{base_uri.rstrip('/')}/{spec.name}_v{spec.version}"
    if df.empty:
        logger.info("nothing to write to %s", target)
        return target
    frame = to_hopsworks_frame(df, dataset, snapshot_date)

    def insert() -> None:
        fs = _feature_store(hopsworks_project_name(base_uri))
        group = fs.get_or_create_feature_group(
            name=spec.name,
            version=spec.version,
            description=spec.description,
            primary_key=list(spec.primary_key),
            event_time=spec.event_time,
            online_enabled=False,
            # DELTA offline-only groups are written by the python engine directly
            # (hops-deltalake); any other format streams the upload through Kafka.
            time_travel_format="DELTA",
        )
        group.insert(frame, wait=True)

    _with_reconnect(f"writing {spec.name}", insert)
    logger.info("upserted %d rows into %s", len(df), target)
    return target


def _hopsworks_read(base_uri: str, dataset: str) -> pd.DataFrame:
    spec = FEATURE_GROUPS[dataset]

    def read() -> pd.DataFrame | None:
        fs = _feature_store(hopsworks_project_name(base_uri))
        # hsfs answers a missing group with None. Any exception is a real
        # failure and must not pass for "no data": a rebuild without its
        # rankings would silently drop every ranking feature.
        group = fs.get_feature_group(name=spec.name, version=spec.version)
        return None if group is None else group.read(dataframe_type="pandas")

    frame = _with_reconnect(f"reading {spec.name}", read)
    if frame is None:
        logger.info("feature group %s does not exist yet", spec.name)
        return pd.DataFrame()
    if dataset == PREDICTIONS:
        frame = frame.drop(columns=["run_date"], errors="ignore")
    return frame
