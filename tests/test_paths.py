"""ASR_PATH_MAP (config/paths.py): old-box absolute paths are rewritten where they are used."""
import pytest

from config import paths
from config.parser import Parser

OLD, NEW = "/home/jovyan/asr-shared/csiargka", "/data/sdp-asr-segr/common/csiargka"


def test_unset_map_leaves_paths_alone(monkeypatch):
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    assert paths.remap(f"{OLD}/cache/x.wav") == f"{OLD}/cache/x.wav"


def test_prefix_is_rewritten_only_on_a_path_boundary(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, f"{OLD}/={NEW}")
    assert paths.remap(f"{OLD}/cache/datasets/hungarian/fleurs/data/1.wav") == \
        f"{NEW}/cache/datasets/hungarian/fleurs/data/1.wav"
    assert paths.remap(OLD) == NEW
    assert paths.remap(f"{OLD}2/x.wav") == f"{OLD}2/x.wav"  # another folder that merely starts the same
    assert paths.remap("tmp") == "tmp" and paths.remap(None) is None


def test_several_pairs_first_match_wins(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, f"{OLD}/cache={NEW}/c2; {OLD}={NEW}")
    assert paths.remap(f"{OLD}/cache/a") == f"{NEW}/c2/a"
    assert paths.remap(f"{OLD}/projects/a") == f"{NEW}/projects/a"


def test_malformed_map_is_an_error(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, "/only/a/path")
    with pytest.raises(ValueError, match=paths.ENV_VAR):
        paths.remap("/only/a/path/x")


def test_config_paths_follow_the_map(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, f"{OLD}={NEW}")
    conf = Parser()
    conf.get_args(1)
    assert conf.dataset_path == f"{NEW}/cache/datasets"
    assert conf.hf_cache == f"{NEW}/cache/huggingface"
    assert conf.dual_fuse_args.checkpoint_path == conf.checkpoint_path == f"{NEW}/cache/checkpoints"
    assert conf.tmpdir == "tmp"
