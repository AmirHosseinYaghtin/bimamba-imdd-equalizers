"""Train one configuration and evaluate it on the development test segment.

    python scripts/train.py --config configs/tcnn_6.yaml --seed 0
    python scripts/train.py --config configs/bimamba_1.yaml --seed 1 --set train.lr=3e-4 train.max_steps=5000
    python scripts/train.py --config configs/dc/tcnn_1.yaml --seed 0        # data-centre (simulated) scenario

Writes results/<name>_s<seed>_<hash>_<time>/ with best.pt, log.txt, results.json.
Run from the phase2/ folder (relative paths in the configs are resolved against it).
"""
import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p2eq.utils import load_config, resolve_packed, run_dir, to_jsonable  # noqa: E402


def resolve(cfg):
    if cfg["data"].get("source") == "sim":          # data-centre scenario: simulated on the fly
        return cfg
    cfg["data"]["packed"] = resolve_packed(cfg["data"]["packed"], ROOT)
    extra = cfg["data"].get("extra_train") or os.environ.get("P2EQ_EXTRA", "").split()
    cfg["data"]["extra_train"] = [resolve_packed(p, ROOT) for p in extra]
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.lr=3e-4")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = resolve(load_config(a.config, a.set))
    out = run_dir(a.out, cfg, a.seed)
    (out / "config.json").write_text(json.dumps(to_jsonable(cfg), indent=1))
    if cfg["data"].get("source") == "sim":
        from p2eq.train_sim import run_sim  # imports torch
        run_sim(cfg, out, a.seed, a.device)
    else:
        from p2eq.train import run          # imports torch
        run(cfg, out, a.seed, a.device)
    print("results in", out)


if __name__ == "__main__":
    main()
