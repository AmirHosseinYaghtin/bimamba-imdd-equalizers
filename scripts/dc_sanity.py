"""Local checks of the data-centre training path (a few minutes; GPU used if present).

    python scripts/dc_sanity.py

1. simulator tests (tests/test_sim.py)
2. tiny train + evaluate runs through scripts/train.py for T-1, T-3, T-4 and M-3 on the
   simulated link (checks the GPU data stream, the io modes, checkpoints and result files;
   numbers are meaningless)
3. one tiny baseline run (FFE + 1-tap MLSE) on the same test segments
Delete results/_dc_sanity and the results/dcbaseline_* folder it makes afterwards.
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TINY = ["crop.len=512", "crop.margin=64", "train.max_steps=40", "train.eval_every=20", "data.val_crops=1",
        "eval.rops=[-6, -4]", "eval.symbols=2000"]


def sh(*args):
    print("\n$", " ".join(map(str, args)), flush=True)
    if subprocess.run([sys.executable, *map(str, args)], cwd=ROOT).returncode:
        sys.exit(f"FAILED: {' '.join(map(str, args))}")


if __name__ == "__main__":
    sh("tests/test_sim.py")
    out = ROOT / "results" / "_dc_sanity"
    small_tcnn = ["model.channels=16", "model.dilations=[1, 2, 4, 8, 16]"]
    for cfg in ("tcnn_1", "tcnn_3", "tcnn_4"):
        sh("scripts/train.py", "--config", f"configs/dc/{cfg}.yaml", "--out", out, "--set", *TINY, *small_tcnn)
    sh("scripts/train.py", "--config", "configs/dc/bimamba_3.yaml", "--out", out, "--set", *TINY,
       "model.d_model=16", "model.n_layers=2")
    sh("scripts/sim_baselines.py", "--baseline", "ffe15_mlse1", "--train-symbols", "5000",
       "--set", "eval.rops=[-6, -4]", "eval.symbols=2000")
    print("\nDATA-CENTRE SANITY CHECKS PASSED (delete results/_dc_sanity and results/dcbaseline_* when done)")
