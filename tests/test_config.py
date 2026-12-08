import os
from pathlib import Path

from ragsuite.core.config import load_conf

REPO_DIR = Path(__file__).resolve().parents[1]


def test_config_load(proj_dir):
    conf = load_conf()

    assert str(conf.paths.proj_dir) == str(proj_dir)
    assert isinstance(conf.paths.chroma_index_dir, Path)
    assert conf.prompt_templ_lst.system.input_variables is not None
    assert conf.prompt_templ_lst.system.template is not None
    assert str(conf.paths.chroma_index_dir) == os.path.join(str(proj_dir), "cache/chroma_index")


def test_path_resolution(proj_dir):
    conf = load_conf()

    assert conf.paths.cache_dir.is_absolute()
    assert conf.paths.chroma_index_dir.is_absolute()
    assert conf.llm.base_url.startswith("http")


def test_pipeline_sections_are_loaded(proj_dir):
    conf = load_conf()

    assert conf.cache.ttl_seconds > 0
    assert conf.splitter.buffer_size >= 0
    assert 0 <= conf.splitter.breakpoint_percentile <= 100
    assert conf.router.short_query_max_words > 0
    assert conf.router.quantity > 0
    assert conf.retrieval.top_k > 0
    assert conf.retrieval.rrf_top_k > 0


def test_config_load_no_env(monkeypatch):
    load_conf.cache_clear()
    monkeypatch.delenv("PROJ_DIR", raising=False)

    conf = load_conf()
    assert conf.paths.proj_dir == REPO_DIR
