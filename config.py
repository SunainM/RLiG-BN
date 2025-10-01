# config.py
from __future__ import annotations
import os
import yaml
from typing import Any, Dict, Iterable, List


def _expand(v: Any) -> Any:
    if isinstance(v, str):
        return os.path.expanduser(os.path.expandvars(v))
    if isinstance(v, list):
        return [_expand(x) for x in v]
    if isinstance(v, dict):
        return {k: _expand(v) for k, v in v.items()}
    return v


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    return _expand(cfg)


def get(cfg: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

# ---------- typed helpers (quiet Pylance) ----------


def get_str(cfg: Dict[str, Any], *keys: str, default: str | None = None) -> str:
    v = get(cfg, *keys, default=default)
    if v is None:
        if default is None:
            raise KeyError(".".join(keys))
        return default
    return str(v)


def get_int(cfg: Dict[str, Any], *keys: str, default: int | None = None) -> int:
    v = get(cfg, *keys, default=default)
    if v is None:
        if default is None:
            raise KeyError(".".join(keys))
        return default
    if isinstance(v, bool):  # avoid bool->int surprises
        return int(v)
    return int(v)


def get_float(cfg: Dict[str, Any], *keys: str, default: float | None = None) -> float:
    v = get(cfg, *keys, default=default)
    if v is None:
        if default is None:
            raise KeyError(".".join(keys))
        return default
    return float(v)


def get_bool(cfg: Dict[str, Any], *keys: str, default: bool | None = None) -> bool:
    v = get(cfg, *keys, default=default)
    if isinstance(v, bool):
        return v
    if v is None:
        if default is None:
            raise KeyError(".".join(keys))
        return default
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"cannot parse bool from {v!r}")


def get_list(cfg: Dict[str, Any], *keys: str, default: List[Any] | None = None) -> List[Any]:
    v = get(cfg, *keys, default=default)
    if v is None:
        return [] if default is None else default
    if isinstance(v, list):
        return v
    # allow comma-separated strings
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip() != ""]
    return [v]


def get_set_of_ints(cfg: Dict[str, Any], *keys: str, default: str | list[int] | None = None) -> set[int]:
    v = get(cfg, *keys, default=default)
    if v is None:
        return set()
    if isinstance(v, list):
        return {int(x) for x in v}
    if isinstance(v, str):
        return {int(x) for x in v.split(",") if x.strip() != ""}
    return {int(v)}
