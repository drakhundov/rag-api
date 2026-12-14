import json

import pytest

from ragsuite.store import JSONDiskStore


@pytest.fixture
def root(tmp_path):
    # Not tmp_path itself: the autouse proj_dir fixture keeps config.json there.
    return tmp_path / "store"


def test_construction_creates_nothing(root):
    JSONDiskStore(root)

    assert not root.exists()


def test_nested_keys_create_their_directories(root):
    store = JSONDiskStore(root)

    store.dump({"v": 1}, "apps/abc/app")

    assert json.loads((root / "apps" / "abc" / "app.json").read_text()) == {"v": 1}
    assert store.load("apps/abc/app") == {"v": 1}
    assert store.exists("apps/abc/app") and not store.exists("apps/abc/other")


def test_default_mode_x_refuses_to_overwrite(root):
    store = JSONDiskStore(root)
    store.dump({"v": 1}, "k")

    with pytest.raises(FileExistsError):
        store.dump({"v": 2}, "k")
    assert store.load("k") == {"v": 1}


def test_mode_w_overwrites(root):
    store = JSONDiskStore(root, mode="w")
    store.dump({"v": 1}, "k")
    store.dump({"v": 2}, "k")

    assert store.load("k") == {"v": 2}
    # The atomic write leaves no temporary file behind.
    assert [p.name for p in root.iterdir()] == ["k.json"]


def test_mode_can_be_chosen_per_call(root):
    store = JSONDiskStore(root)  # "x" by default
    store.dump({"v": 1}, "k")

    store.dump({"v": 2}, "k", mode="w")

    assert store.load("k") == {"v": 2}


def test_dump_without_key_generates_one(root):
    store = JSONDiskStore(root)

    key = store.dump({"v": 1})

    assert store.load(key) == {"v": 1}


@pytest.mark.parametrize("mode", ["a", "r", ""])
def test_unknown_modes_are_rejected(root, mode):
    with pytest.raises(ValueError, match="write mode"):
        JSONDiskStore(root, mode=mode)
    with pytest.raises(ValueError, match="write mode"):
        JSONDiskStore(root).dump({}, "k", mode=mode)


@pytest.mark.parametrize("key", ["../x", "a/../../x", "/abs", "a//b", "./a", "a/", ""])
def test_keys_must_stay_inside_the_root(root, key):
    with pytest.raises(ValueError, match="Invalid key"):
        JSONDiskStore(root).path(key)


@pytest.mark.parametrize("mode", ["x", "w"])
def test_unserializable_data_leaves_no_file(root, mode):
    store = JSONDiskStore(root)

    with pytest.raises(TypeError):
        store.dump({"v": object()}, "k", mode=mode)
    assert not store.exists("k")


def test_keys_lists_json_files_sorted(root):
    store = JSONDiskStore(root)
    for key in ["b", "a", "sub/c"]:
        store.dump({}, key)
    (root / "stray.tmp").write_text("")

    assert store.keys() == ["a", "b"]
    assert store.keys("sub") == ["sub/c"]
    assert store.keys("missing") == []


def test_delete_ignores_missing_keys(root):
    store = JSONDiskStore(root)
    store.dump({}, "k")

    store.delete("k")
    store.delete("k")

    assert not store.exists("k")
