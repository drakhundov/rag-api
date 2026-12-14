import json

from ragsuite.api.AppStore import AppStore


def test_record_lives_in_the_app_directory_next_to_its_index(tmp_path):
    store = AppStore(tmp_path)

    app = store.create("demo")

    record = json.loads((tmp_path / app.app_id / "app.json").read_text())
    assert record["name"] == "demo" and record["token_version"] == 1
    assert store.index_dir(app.app_id) == tmp_path / app.app_id / "index"
    assert store.get(app.app_id) == app


def test_rotating_overwrites_the_record_with_a_new_version(tmp_path):
    store = AppStore(tmp_path)
    app = store.create("demo")

    rotated = store.rotate_token(app.app_id)

    assert rotated.token_version == 2
    assert store.get(app.app_id).token_version == 2


def test_unknown_and_malformed_ids_are_not_found(tmp_path):
    store = AppStore(tmp_path)

    assert store.get("0" * 32) is None
    assert store.get("../etc") is None
    assert store.rotate_token("0" * 32) is None
