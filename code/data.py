"""Duke-2013 (Fang et al., TMI 2013) loader: 18 real noisy/registered-average SD-OCT pairs, 450x900, uint8."""
import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from skimage import io

URL = "https://people.duke.edu/~sf59/Datasets/Final_Publication_2013_SBSDI.zip"
SUB = "Final_Publication_2013_SBSDI_sourcecode_withpcode/For synthetic experiments"
SEED = 0


def ensure_data(root):
    root = Path(root)
    d = root / SUB
    if d.is_dir():
        return d
    root.mkdir(parents=True, exist_ok=True)
    z = root / "SBSDI.zip"
    if not z.exists():
        print(f"downloading {URL} (455 MB) ...")
        subprocess.run(["curl", "-L", "--retry", "5", "-o", str(z), URL], check=True)
    with zipfile.ZipFile(z) as f:
        f.extractall(root)
    return d


def load_pairs(d):
    ids = sorted((p.name for p in Path(d).iterdir() if (p / "average.tif").exists()), key=int)
    pairs = {}
    for i in ids:
        noisy = io.imread(Path(d) / i / "test.tif").astype(np.float32) / 255.0
        ref = io.imread(Path(d) / i / "average.tif").astype(np.float32) / 255.0
        pairs[i] = (noisy, ref)
    return pairs


def make_split(ids, path, n_train=10, n_val=2):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng(SEED)
    perm = [ids[k] for k in rng.permutation(len(ids))]
    split = {"seed": SEED, "train": sorted(perm[:n_train], key=int),
             "val": sorted(perm[n_train:n_train + n_val], key=int),
             "test": sorted(perm[n_train + n_val:], key=int)}
    path.write_text(json.dumps(split, indent=1))
    return split


def random_crops(pairs, ids, n, size, rng):
    xs, ys = np.empty((n, 1, size, size), np.float32), np.empty((n, 1, size, size), np.float32)
    for k in range(n):
        noisy, ref = pairs[ids[rng.integers(len(ids))]]
        r = rng.integers(noisy.shape[0] - size + 1)
        c = rng.integers(noisy.shape[1] - size + 1)
        a, b = noisy[r:r + size, c:c + size], ref[r:r + size, c:c + size]
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        xs[k, 0], ys[k, 0] = a, b
    return xs, ys
