"""Feature store reads and writes."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from padel_predictor.common import storage


def test_missing_dataset_reads_as_empty(tmp_path):
    assert storage.read_dataset(str(tmp_path), storage.RAW_MATCHES).empty
    assert storage.read_latest_snapshot(str(tmp_path), storage.FEATURES).empty


def test_snapshots_accumulate_and_read_back(tmp_path):
    base = str(tmp_path / "store")
    storage.write_snapshot(pd.DataFrame({"a": [1]}), base, storage.RAW_MATCHES, dt.date(2026, 1, 1))
    storage.write_snapshot(pd.DataFrame({"a": [2]}), base, storage.RAW_MATCHES, dt.date(2026, 1, 2))

    combined = storage.read_dataset(base, storage.RAW_MATCHES)
    assert combined["a"].tolist() == [1, 2]

    latest = storage.read_latest_snapshot(base, storage.RAW_MATCHES)
    assert latest["a"].tolist() == [2]


def test_snapshot_path_is_partitioned_by_date(tmp_path):
    base = str(tmp_path / "store")
    written = storage.write_snapshot(
        pd.DataFrame({"a": [1]}), base, storage.PREDICTIONS, dt.date(2026, 3, 4)
    )
    assert "run_date=2026-03-04" in written
    assert Path(written).is_file()


def test_rewriting_the_same_date_replaces_that_snapshot(tmp_path):
    base = str(tmp_path / "store")
    day = dt.date(2026, 1, 1)
    storage.write_snapshot(pd.DataFrame({"a": [1]}), base, storage.FEATURES, day)
    storage.write_snapshot(pd.DataFrame({"a": [9]}), base, storage.FEATURES, day)
    assert storage.read_dataset(base, storage.FEATURES)["a"].tolist() == [9]


def test_a_second_write_on_the_same_date_keeps_the_earlier_rows(tmp_path):
    # A backfill chunk ending today and the daily run share one snapshot.
    base = str(tmp_path / "store")
    day = dt.date(2026, 1, 1)
    first = pd.DataFrame({"match_id": ["m1", "m2"], "winner": ["A", None]})
    second = pd.DataFrame({"match_id": ["m2", "m3"], "winner": ["B", None]})
    storage.write_snapshot(first, base, storage.RAW_MATCHES, day)
    storage.write_snapshot(second, base, storage.RAW_MATCHES, day)

    stored = storage.read_dataset(base, storage.RAW_MATCHES).set_index("match_id")
    assert sorted(stored.index) == ["m1", "m2", "m3"]
    assert stored.loc["m2", "winner"] == "B"


def test_an_empty_write_on_the_same_date_keeps_the_snapshot(tmp_path):
    base = str(tmp_path / "store")
    day = dt.date(2026, 1, 1)
    rankings = pd.DataFrame(
        {"player": ["p1"], "snapshot_date": [pd.Timestamp("2025-12-29")], "rank_points": [900.0]}
    )
    storage.write_snapshot(rankings, base, storage.RAW_RANKINGS, day)
    storage.write_snapshot(rankings.iloc[0:0], base, storage.RAW_RANKINGS, day)
    assert len(storage.read_dataset(base, storage.RAW_RANKINGS)) == 1


def test_predictions_of_two_runs_on_one_day_are_both_kept(tmp_path):
    # A match that started between the runs is no longer predicted by the second.
    base = str(tmp_path / "store")
    day = dt.date(2026, 1, 1)
    morning = pd.DataFrame({"match_id": ["m1", "m2"], "probability_team_a": [0.6, 0.4]})
    evening = pd.DataFrame({"match_id": ["m2"], "probability_team_a": [0.45]})
    storage.write_snapshot(morning, base, storage.PREDICTIONS, day)
    storage.write_snapshot(evening, base, storage.PREDICTIONS, day)

    stored = storage.read_dataset(base, storage.PREDICTIONS).set_index("match_id")
    assert stored["probability_team_a"].to_dict() == {"m1": 0.6, "m2": 0.45}


def test_remote_uris_are_detected_and_joined():
    assert storage.is_remote("gs://bucket/prefix")
    assert not storage.is_remote("/local/path")
    assert not storage.is_remote("file:///local/path")
    assert storage.join_uri("gs://bucket", "features", "x.parquet") == (
        "gs://bucket/features/x.parquet"
    )


@pytest.fixture
def object_store(tmp_path):
    """An fsspec in-memory bucket: the same code path as gs://, without a network."""
    fsspec = pytest.importorskip("fsspec")
    base = f"memory://{tmp_path.name}"
    yield base
    memory = fsspec.filesystem("memory")
    if memory.exists(f"/{tmp_path.name}"):
        memory.rm(f"/{tmp_path.name}", recursive=True)


def test_an_object_store_reads_back_every_snapshot(object_store):
    frame = pd.DataFrame({"match_id": ["a", "b"], "x": [1, 2]})
    storage.write_snapshot(frame, object_store, storage.FEATURES, dt.date(2026, 11, 30))
    storage.write_snapshot(
        frame.assign(x=[3, 4]), object_store, storage.FEATURES, dt.date(2026, 12, 1)
    )
    assert len(storage.read_dataset(object_store, storage.FEATURES)) == 4
    latest = storage.read_latest_snapshot(object_store, storage.FEATURES)
    assert latest["x"].tolist() == [3, 4]


def test_a_missing_dataset_on_an_object_store_reads_as_empty(object_store):
    assert storage.read_dataset(object_store, storage.RAW_MATCHES).empty
    assert storage.read_latest_snapshot(object_store, storage.FEATURES).empty


def test_hopsworks_uris_select_the_hopsworks_backend():
    assert storage.is_hopsworks("hopsworks://padel_predictor")
    assert not storage.is_remote("hopsworks://padel_predictor")
    assert storage.hopsworks_project_name("hopsworks://padel_predictor/") == "padel_predictor"


def test_a_malformed_hopsworks_uri_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="hopsworks://<project>"):
        storage.hopsworks_project_name("hopsworks://")


def test_every_dataset_has_a_feature_group_with_its_key_and_event_time():
    for dataset in (
        storage.RAW_MATCHES,
        storage.RAW_RANKINGS,
        storage.FEATURES,
        storage.PREDICTIONS,
    ):
        spec = storage.FEATURE_GROUPS[dataset]
        assert spec.primary_key and spec.event_time


def test_frames_are_coerced_for_hopsworks():
    frame = pd.DataFrame(
        {
            "match_id": pd.array(["m1"], dtype="string"),
            "team_a_won": pd.array([pd.NA], dtype="Int64"),
            "team_a_rank_points": pd.array([1.5], dtype="Float64"),
        }
    )
    out = storage.to_hopsworks_frame(frame, storage.PREDICTIONS, dt.date(2026, 11, 4))
    assert out["team_a_won"].dtype == "float64"
    assert out["match_id"].dtype == object
    assert out["run_date"].tolist() == ["2026-11-04"]


def test_hopsworks_writes_upsert_into_the_dataset_s_feature_group(monkeypatch):
    """The backend is driven against a stand-in feature store: no network."""
    calls = {}

    class Group:
        def insert(self, df, wait):
            calls["rows"], calls["wait"] = len(df), wait

    class Store:
        def get_or_create_feature_group(self, **kwargs):
            calls.update(kwargs)
            return Group()

    monkeypatch.setattr(storage, "_feature_store", lambda project: Store())
    uri = storage.write_snapshot(
        pd.DataFrame({"match_id": ["m1"], "played_at": [pd.Timestamp("2026-01-01", tz="UTC")]}),
        "hopsworks://padel_predictor",
        storage.RAW_MATCHES,
        dt.date(2026, 1, 1),
    )
    assert uri == "hopsworks://padel_predictor/raw_matches_v2"
    assert calls["time_travel_format"] == "DELTA"
    assert calls["primary_key"] == ["match_id"]
    assert calls["event_time"] == "played_at"
    assert calls["rows"] == 1 and calls["wait"] is True


def test_an_empty_hopsworks_host_logs_in_to_the_hosted_app(monkeypatch):
    """Actions passes an unset HOPSWORKS_HOST as an empty string, not as absent."""
    hopsworks = pytest.importorskip("hopsworks")
    from hopsworks_common.constants import HOSTS

    from padel_predictor.common.config import reset_caches

    calls = []

    class Login:
        def get_feature_store(self):
            return "fs"

    def fake_login(**kwargs):
        calls.append(kwargs)
        return Login()

    monkeypatch.setenv("HOPSWORKS_HOST", "")
    monkeypatch.setenv("HOPSWORKS_API_KEY", "key")
    monkeypatch.setattr(hopsworks, "login", fake_login)
    reset_caches()
    storage._feature_store.cache_clear()
    try:
        assert storage._feature_store("padel") == "fs"
    finally:
        storage._feature_store.cache_clear()
    assert calls[0]["host"] == HOSTS.SAAS_HOST
    assert calls[0]["project"] == "padel"


class _Group:
    def __init__(self, calls):
        self.calls = calls

    def insert(self, df, wait):
        self.calls.append(("insert", len(df)))

    def read(self, dataframe_type):
        return pd.DataFrame({"match_id": ["m1"]})


def test_a_missing_hopsworks_group_reads_as_empty(monkeypatch):
    class Store:
        def get_feature_group(self, name, version):
            return None  # what hsfs answers for a group that does not exist

    monkeypatch.setattr(storage, "_feature_store", lambda project: Store())
    assert storage.read_dataset("hopsworks://padel_predictor", storage.RAW_RANKINGS).empty


def test_a_dropped_hopsworks_connection_is_retried_with_a_new_login(monkeypatch):
    """A backfill outlives one TLS connection; a reset must not end it."""
    calls, logins = [], []

    class Store:
        def __init__(self, fails):
            self.fails = fails

        def get_or_create_feature_group(self, **kwargs):
            if self.fails:
                raise ConnectionError("EOF occurred in violation of protocol")
            return _Group(calls)

    def feature_store(project):
        logins.append(project)
        return Store(fails=len(logins) == 1)

    feature_store.cache_clear = lambda: calls.append("relogin")
    monkeypatch.setattr(storage, "_feature_store", feature_store)
    monkeypatch.setattr(storage, "_sleep", lambda s: None)

    storage.write_snapshot(
        pd.DataFrame({"match_id": ["m1"], "played_at": [pd.Timestamp("2026-01-01", tz="UTC")]}),
        "hopsworks://padel_predictor",
        storage.RAW_MATCHES,
        dt.date(2026, 1, 1),
    )
    assert calls == ["relogin", ("insert", 1)]
    assert len(logins) == 2


def test_a_persistent_hopsworks_failure_is_raised_not_read_as_no_data(monkeypatch):
    class Store:
        def get_feature_group(self, name, version):
            raise ConnectionError("connection reset")

    monkeypatch.setattr(storage, "_feature_store", lambda project: Store())
    monkeypatch.setattr(storage, "_sleep", lambda s: None)
    with pytest.raises(ConnectionError):
        storage.read_dataset("hopsworks://padel_predictor", storage.RAW_RANKINGS)


def test_a_bad_request_is_not_retried(monkeypatch):
    attempts = []

    class Store:
        def get_feature_group(self, name, version):
            attempts.append(1)
            raise ValueError("schema mismatch")

    monkeypatch.setattr(storage, "_feature_store", lambda project: Store())
    monkeypatch.setattr(storage, "_sleep", lambda s: None)
    with pytest.raises(ValueError):
        storage.read_dataset("hopsworks://padel_predictor", storage.RAW_RANKINGS)
    assert len(attempts) == 1


class FeatureStoreException(Exception):
    """Stands in for hsfs's wrapper around the errors of its transports."""


class DeltaError(Exception):
    """Stands in for deltalake's error, matched by name like the real one."""


def _flaky_read_store(attempts, first_error):
    class Store:
        def get_feature_group(self, name, version):
            attempts.append(1)
            if len(attempts) == 1:
                raise first_error
            return None

    return Store()


def test_a_query_service_timeout_wrapped_by_hsfs_is_retried(monkeypatch):
    from pyarrow import flight

    # What hsfs raised on 22.11.2026: a Flight timeout, wrapped.
    try:
        try:
            raise flight.FlightTimedOutError("Deadline Exceeded")
        except flight.FlightTimedOutError as inner:
            raise FeatureStoreException(
                "Could not read data using Hopsworks Query Service."
            ) from inner
    except FeatureStoreException as wrapped:
        error = wrapped

    attempts = []
    store = _flaky_read_store(attempts, error)
    feature_store = lambda project: store  # noqa: E731
    feature_store.cache_clear = lambda: None
    monkeypatch.setattr(storage, "_feature_store", feature_store)
    monkeypatch.setattr(storage, "_sleep", lambda s: None)

    frame = storage.read_dataset("hopsworks://padel_predictor", storage.RAW_RANKINGS)
    assert frame.empty
    assert len(attempts) == 2


def test_a_lost_hdfs_read_during_a_delta_merge_is_retried(monkeypatch):
    error = DeltaError(
        "Generic DeltaTable error: Parquet error: External: Generic HdfsObjectStore error: "
        "Operation failed: Failed to read 8 bytes from 8791 with result value 0"
    )
    attempts = []
    store = _flaky_read_store(attempts, error)
    feature_store = lambda project: store  # noqa: E731
    feature_store.cache_clear = lambda: None
    monkeypatch.setattr(storage, "_feature_store", feature_store)
    monkeypatch.setattr(storage, "_sleep", lambda s: None)

    storage.read_dataset("hopsworks://padel_predictor", storage.RAW_RANKINGS)
    assert len(attempts) == 2


def test_a_delta_schema_error_is_not_retried(monkeypatch):
    attempts = []
    store = _flaky_read_store(attempts, DeltaError("Schema error: Cannot cast column"))
    monkeypatch.setattr(storage, "_feature_store", lambda project: store)
    monkeypatch.setattr(storage, "_sleep", lambda s: None)
    with pytest.raises(DeltaError):
        storage.read_dataset("hopsworks://padel_predictor", storage.RAW_RANKINGS)
    assert len(attempts) == 1
