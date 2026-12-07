"""Machine-specific path prefixes.

The configs, manifests and blacklists were written on the old Kubeflow box, so they hold absolute paths
under /home/jovyan/asr-shared/csiargka. On another machine, ASR_PATH_MAP rewrites that prefix at the moment
a path is used. The files themselves stay byte-identical: blacklists match manifest paths as exact strings,
and frozen test manifests are checked by sha256.

  export ASR_PATH_MAP=/home/jovyan/asr-shared/csiargka=/data/sdp-asr-segr/common/csiargka

Several pairs are separated by ';' (the first matching prefix wins). Unset: paths are used as written.
"""
import os
from functools import lru_cache

ENV_VAR = "ASR_PATH_MAP"


@lru_cache(maxsize=8)
def _parse(spec):
    pairs = []
    for item in spec.split(";"):
        if not item.strip():
            continue
        old, sep, new = item.strip().partition("=")
        if not sep or not old.strip("/") or not new.strip():
            raise ValueError(f"{ENV_VAR}: expected '<old prefix>=<new prefix>', got '{item}'")
        pairs.append((old.rstrip("/"), new.rstrip("/") or "/"))
    return tuple(pairs)


def path_map():
    return _parse(os.environ.get(ENV_VAR, ""))


def remap(path):
    """`path` with its prefix rewritten by ASR_PATH_MAP; anything else (relative paths, None) unchanged."""
    if not isinstance(path, str):
        return path
    for old, new in path_map():
        if path == old or path.startswith(old + "/"):
            return new + path[len(old):]
    return path
