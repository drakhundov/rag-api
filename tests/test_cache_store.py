import os
import time

from ragsuite.store import CacheStore


def test_set_then_get_returns_the_data(proj_dir):
    store = CacheStore("documents")
    value = {"a": 1, "b": [1, 2, 3]}

    assert store.set("hash_bin", value) is True
    assert (proj_dir / "cache" / "documents" / "hash_bin.json").exists()
    assert store.get("hash_bin") == (True, value)


def test_get_missing_key_is_a_miss():
    store = CacheStore("documents")

    assert store.get("nonexistent_cache_key") == (False, None)


def test_set_does_not_overwrite_an_existing_key():
    store = CacheStore("documents")
    store.set("key", {"v": 1})

    assert store.set("key", {"v": 2}) is False
    assert store.get("key") == (True, {"v": 1})


def test_set_rejects_non_serializable_data_without_leaving_a_file(proj_dir):
    store = CacheStore("documents")

    assert store.set("bad", {"v": object()}) is False
    assert not (proj_dir / "cache" / "documents" / "bad.json").exists()


def test_expired_entry_is_removed():
    store = CacheStore("documents")
    store.set("old", {"v": 1})
    path = store.local_disk_store.construct_path("old")
    past = time.time() - store.ttl_seconds - 10
    os.utime(path, (past, past))

    assert store.get("old") == (False, None)
    assert not path.exists()


def test_retrieve_all_cache():
    store = CacheStore("documents")
    store.set("k1", {"v": 1})
    store.set("k2", {"v": 2})

    assert store.retrieve_all_cache() == (True, {"k1": {"v": 1}, "k2": {"v": 2}})
