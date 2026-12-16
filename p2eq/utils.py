"""Config loading, seeding, run ids, logging."""
import copy, datetime, hashlib, json, os, random, subprocess
from pathlib import Path

import numpy as np
import yaml


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _number(v):
    """PyYAML follows YAML 1.1, which reads '3e-4' (no decimal point) as a STRING.
    Turn such strings into numbers so `--set train.lr=3e-4` works as expected."""
    if isinstance(v, str):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
    return v


def load_config(path, overrides=()):
    """YAML with an optional `base:` key (path relative to the file) merged underneath.
    overrides: strings like 'train.max_steps=200' or 'model.channels=32' (YAML-parsed);
    'name=<run name>' renames the run."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    name = cfg.pop("name", path.stem)
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = deep_merge(base, cfg)
    for o in overrides:
        key, val = o.split("=", 1)
        if key == "name":                      # an explicit run name wins over the file's
            name = str(yaml.safe_load(val))
            continue
        d = cfg
        *head, last = key.split(".")
        for h in head:
            d = d.setdefault(h, {})
        d[last] = _number(yaml.safe_load(val))
    cfg["name"] = name
    return cfg


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_commit(repo):
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return None


def config_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


def run_dir(root, cfg, seed):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = Path(root) / f"{cfg['name']}_s{seed}_{config_hash(cfg)}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_packed(path, root):
    """Where a packed dataset lives. If the environment variable P2EQ_DATA_DIR is set (CI
    jobs set it to the folder the data were downloaded into), the dataset is looked up
    there by folder name; otherwise relative paths are resolved against `root` (phase2/)."""
    p = Path(path)
    env = os.environ.get("P2EQ_DATA_DIR")
    if env:
        return str(Path(env) / p.name)
    if p.is_absolute():
        return str(p)
    q = (Path(root) / p).resolve()
    if not q.exists() and len(p.parts) == 1:          # a bare dataset name: look in data/phase2_packed
        alt = (Path(root) / ".." / "data" / "phase2_packed" / p).resolve()
        if alt.exists():
            return str(alt)
    return str(q)


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, *msg):
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.f.write(line + "\n")


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x
