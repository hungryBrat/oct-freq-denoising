"""DIP Project 28 entry point. `python main.py --all` reproduces every table and figure from scratch."""
import argparse
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")  # 6 BM3D worker processes x full-width BLAS oversubscribes the CPU

import numpy as np

import data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
DATA = Path(os.environ.get("DUKE_DIR", ROOT / "data"))
VARIANTS = ["A", "B", "C"]


def setup():
    OUT.mkdir(exist_ok=True)
    d = data.ensure_data(DATA)
    pairs = data.load_pairs(d)
    split = data.make_split(list(pairs), OUT / "split.json")
    return pairs, split


def check(pairs, split):
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print("cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("gpu:", p.name, f"{p.total_memory / 2**30:.1f} GiB")
    print(f"{len(pairs)} pairs:", {k: v[0].shape for k, v in list(pairs.items())[:3]}, "...")
    print("split:", split)
    noisy, ref = pairs[split["val"][0]]
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(noisy))))
    fig, ax = plt.subplots(2, 2, figsize=(11, 6))
    ax[0, 0].imshow(noisy, cmap="gray", vmin=0, vmax=1); ax[0, 0].set_title("noisy B-scan (single frame)")
    ax[0, 1].imshow(ref, cmap="gray", vmin=0, vmax=1); ax[0, 1].set_title("registered average (reference)")
    ax[1, 0].imshow(spec, cmap="magma"); ax[1, 0].set_title("log-magnitude spectrum of noisy")
    for a in ax.flat[:3]:
        a.axis("off")
    allr = np.concatenate([pairs[i][1].ravel() for i in pairs])
    alln = np.concatenate([pairs[i][0].ravel() for i in pairs])
    ax[1, 1].hist(alln, 128, alpha=.6, label="noisy", density=True)
    ax[1, 1].hist(allr, 128, alpha=.6, label="average", density=True)
    ax[1, 1].set_yscale("log"); ax[1, 1].legend(); ax[1, 1].set_title("intensity histogram (all 18 pairs)")
    fig.tight_layout(); fig.savefig(OUT / "fig_pair.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--train", nargs="*", help="variants to train (default A B C)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all", action="store_true", help="check + classical + train missing checkpoints + eval")
    a = ap.parse_args()
    pairs, split = setup()
    if a.check or a.all:
        check(pairs, split)
    if a.classical or a.all:
        import evaluate
        evaluate.run_classical(pairs, split, OUT)
    if a.train is not None or a.all:
        import train
        todo = a.train or VARIANTS
        if a.all:
            todo = [v for v in VARIANTS if not (OUT / f"ckpt_{v}.pt").exists()]
        for v in todo:
            train.train(v, pairs, split, OUT, steps=a.steps)
    if a.eval or a.all:
        import evaluate
        evaluate.run_eval(pairs, split, OUT)


if __name__ == "__main__":
    main()
