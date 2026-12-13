"""Fixed-step-budget training of one THFN-lite variant (T = 1, L1, Adam 2e-4, 128-px paired crops, fp32)."""
import csv
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import data
import thfn
from metrics import psnr


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train(variant, pairs, split, out, steps=1500, batch=16, crop=128, lr=2e-4, val_every=100, seed=0):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(seed)
    rng = np.random.default_rng(seed)
    net = thfn.THFNLite(variant).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    log_path, ck_path = out / f"train_{variant}.csv", out / f"ckpt_{variant}.pt"
    val_noisy = np.mean([psnr(pairs[i][0], pairs[i][1]) for i in split["val"]])
    best, step, t0 = -1.0, 0, time.time()
    with open(log_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "seconds", "train_l1", "val_psnr", "val_psnr_noisy"])
        run_loss = []
        while True:
            x, y = data.random_crops(pairs, split["train"], batch, crop, rng)
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            loss = F.l1_loss(net(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            run_loss.append(loss.item()); step += 1
            elapsed = time.time() - t0
            done = step >= steps
            if step % val_every == 0 or done:
                net.eval()
                vp = np.mean([psnr(thfn.infer_full(net, pairs[i][0], dev), pairs[i][1]) for i in split["val"]])
                net.train()
                w.writerow([step, round(elapsed, 1), round(float(np.mean(run_loss)), 5), round(vp, 3), round(val_noisy, 3)])
                fh.flush()
                print(f"[{variant}] step {step} {elapsed:5.0f}s L1 {np.mean(run_loss):.4f} val {vp:.2f} dB (noisy {val_noisy:.2f})", flush=True)
                run_loss = []
                if vp > best:
                    best = vp
                    torch.save({"variant": variant, "state": net.state_dict(), "step": step, "val_psnr": float(vp)}, ck_path)
            if done:
                break
    return best
