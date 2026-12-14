import json

from ragsuite.store import JSONDiskStore, ServiceStore, SessionStore


def test_session_is_stored_in_the_service_directory(proj_dir):
    store = SessionStore(svc_id="test_svc")
    data = {
        "string_key": "string_value",
        "nested_dict": {"inner_key": "inner_value"},
        "list_key": ["item1", "item2"],
    }

    assert store.record(data, session_id="format_test_id") is True

    expected_file = proj_dir / "sessions" / "test_svc" / "format_test_id.json"
    assert expected_file.exists()
    assert json.loads(expected_file.read_text(encoding="utf-8")) == data


def test_load_returns_the_recorded_session():
    store = SessionStore(svc_id="test_svc")
    store.record({"key": "value"}, session_id="sid")

    assert store.load("sid") == (True, {"key": "value"})


def test_load_missing_session():
    store = SessionStore(svc_id="test_svc")

    assert store.load("missing") == (False, None)


def test_record_collision_returns_false():
    store = SessionStore(svc_id="test_svc")
    store.record({"v": 1}, session_id="sid")

    assert store.record({"v": 2}, session_id="sid") is False
    assert store.load("sid") == (True, {"v": 1})


def test_record_non_serializable_returns_false():
    store = SessionStore(svc_id="test_svc")

    assert store.record({"v": object()}, session_id="sid") is False


def test_session_store_is_a_service_store_under_the_sessions_directory(proj_dir):
    store = SessionStore(svc_id="test_svc")

    assert isinstance(store, ServiceStore) and isinstance(store, JSONDiskStore)
    assert store.svc_id == "test_svc"
    assert store.root == proj_dir / "sessions" / "test_svc"
