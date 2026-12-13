"""Whole pipeline on one never-seen image, in 7 printed stages. Run from project/:

    .venv/bin/python demo/run_unseen.py --human 17            # Duke "real experiments on Humans" scan 17
    .venv/bin/python demo/run_unseen.py --mouse               # Duke mouse scan (different species)
    .venv/bin/python demo/run_unseen.py path/to/scan.png [--ref path/to/clean.png]

Parameters are frozen: classical ones from outputs/params.csv (tuned on val 12/15), networks from outputs/ckpt_*.pt.
Nothing is re-tuned or re-trained on the new image. Results go to demo/runs/<name>/.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
from skimage import io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import classical as C  # noqa: E402
import metrics as M  # noqa: E402
import thfn  # noqa: E402
from evaluate import band_error, radial_profile, zoom_box  # noqa: E402

OUT = ROOT / "outputs"
DUKE = ROOT / "data" / "Final_Publication_2013_SBSDI_sourcecode_withpcode"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_MEAN = (0.316, 0.366)
SHOW = ["Noisy input", "Gaussian LPF", "Butterworth LPF", "Wavelet BayesShrink", "NLM", "BM3D", "FDFF-classic",
        "A: U-Net", "B: +FreqSkip", "C: +FreqSkip+FFTGate", "C + DC fix"]


def stage(k, msg):
    print(f"\n[{k}/7] {msg}", flush=True)


def to_unit(a):
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114]) if a.shape[-1] >= 3 else a[..., 0]
    if np.issubdtype(a.dtype, np.integer):
        return (a / np.iinfo(a.dtype).max).astype(np.float32)
    a = a.astype(np.float32)
    return a / a.max() if a.max() > 1 else a


def load(a):
    if a.human:
        d = DUKE / "For real experiments on Humans" / str(a.human)
        return (to_unit(io.imread(d / "test.tif")), np.mean([to_unit(io.imread(d / f"{j}.tif")) for j in range(1, 5)], 0),
                f"human{a.human}", "mean of the 4 neighbouring slices (approximate: not the same slice)")
    if a.mouse:
        d = DUKE / "For real experiments on Mouse" / "One time"
        return (to_unit(io.imread(d / "test.tif")), np.mean([to_unit(io.imread(d / f"{j}.tif")) for j in range(1, 5)], 0),
                "mouse", "mean of the 4 neighbouring slices (approximate: not the same slice)")
    x = to_unit(io.imread(a.image))
    ref = to_unit(io.imread(a.ref)) if a.ref else None
    if ref is not None and ref.shape != x.shape:
        sys.exit(f"reference shape {ref.shape} != image shape {x.shape}")
    return x, ref, a.name or Path(a.image).stem, ("user-supplied" if a.ref else None)


def unseen_proof(x):
    """Pixel hash of the input vs every Duke-2013 image the project trained, tuned or tested on."""
    h = hashlib.md5(np.round(x * 255).astype(np.uint8).tobytes()).hexdigest()
    seen = {}
    for p in sorted((DUKE / "For synthetic experiments").glob("*/*.tif")):
        a = to_unit(io.imread(p))
        seen[hashlib.md5(np.round(a * 255).astype(np.uint8).tobytes()).hexdigest()] = p
    return h, seen.get(h)


def run_all(x, scale, p):
    out, sec = {"Noisy input": x}, {}

    def timed(name, fn):
        t = time.time()
        out[name] = fn()
        if DEV == "cuda":
            torch.cuda.synchronize()
        sec[name] = time.time() - t
        print(f"    {name:<24s}{sec[name]:7.2f} s", flush=True)

    stage(3, f"Classical frequency ladder (frozen params, D0 scaled by {scale:.2f} for this image size)")
    timed("Gaussian LPF", lambda: C.gaussian_lpf(x, p["Gaussian LPF"]["d0"] * scale))
    timed("Butterworth LPF", lambda: C.butterworth_lpf(x, p["Butterworth LPF"]["d0"] * scale))
    timed("Wavelet BayesShrink", lambda: C.wavelet_bayes(x, p["Wavelet BayesShrink"]["scale"]))
    timed("Unsharp mask", lambda: C.unsharp(x, p["Unsharp mask"]["amount"]))

    stage(4, "Non-local denoisers (NLM, BM3D: the slow CPU step)")
    timed("NLM", lambda: C.nlm(x, p["NLM"]["h_mult"]))
    timed("BM3D", lambda: C.bm3d(x, p["BM3D"]["sigma"], p["BM3D"]["domain"]))

    stage(5, f"FDFF-classic wavelet fusion: LL from BM3D, details = soft(w*NLM + (1-w)*BM3D), "
             f"w={p['FDFF-classic']['w']:g}, k={p['FDFF-classic']['k']:g}")
    timed("FDFF-classic", lambda: C.fdff_classic(x, out["BM3D"], out["NLM"], p["FDFF-classic"]["w"], p["FDFF-classic"]["k"]))

    stage(6, f"THFN-lite networks A / B / C on {DEV.upper()} (+ DC fix: output mean := input mean)")
    for v, name in [("A", "A: U-Net"), ("B", "B: +FreqSkip"), ("C", "C: +FreqSkip+FFTGate")]:
        st = torch.load(OUT / f"ckpt_{v}.pt", map_location=DEV, weights_only=False)
        net = thfn.THFNLite(v).to(DEV).eval()
        net.load_state_dict(st["state"])
        thfn.infer_full(net, x, DEV)
        timed(name, lambda: thfn.infer_full(net, x, DEV))
        y = out[name]
        out[f"{v} + DC fix"] = np.clip(y - y.mean() + x.mean(), 0, 1)
    sec.update({f"{v} + DC fix": sec[n] for v, n in [("A", "A: U-Net"), ("B", "B: +FreqSkip"), ("C", "C: +FreqSkip+FFTGate")]})
    return out, sec


def score(out, sec, x, ref):
    rois = M.pick_rois(ref if ref is not None else C.gaussian_lpf(x, 30 * x.shape[0] / 450))
    rows = []
    for m, y in out.items():
        r = dict(method=m, CNR=M.cnr(y, rois), ENL=M.enl(y, rois), EPI=M.epi(y, x), mean=float(y.mean()))
        if ref is not None:
            lo, hi = band_error(y, ref)
            r.update(PSNR=M.psnr(y, ref), SSIM=M.ssim(y, ref), EPI_ref=M.epi_ref(y, ref),
                     Bias=float((y - ref).mean()), err_low=lo, err_high=hi)
        r["seconds"] = sec.get(m, 0.0)
        rows.append(r)
    return pd.DataFrame(rows).set_index("method")


def figures(out, x, ref, df, d, title):
    import matplotlib.pyplot as plt
    rs, cs = zoom_box(ref if ref is not None else C.gaussian_lpf(x, 30), *[min(v, s) for v, s in zip((150, 300), x.shape)])
    panels = [(m, out[m]) for m in SHOW] + ([("Reference", ref)] if ref is not None else [])

    def lab(m):
        if m == "Reference" or ref is None:
            return m
        return f"{m}\n{df.loc[m, 'PSNR']:.2f} dB / SSIM {df.loc[m, 'SSIM']:.3f}"

    fig, ax = plt.subplots(2, 2, figsize=(12, 6.5))
    ax[0, 0].imshow(x, cmap="gray", vmin=0, vmax=1); ax[0, 0].set_title(f"{title}: input {x.shape[0]}x{x.shape[1]}")
    ax[0, 0].add_patch(plt.Rectangle((cs.start, rs.start), cs.stop - cs.start, rs.stop - rs.start, fill=False, ec="yellow"))
    ax[0, 1].imshow(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x)))), cmap="magma"); ax[0, 1].set_title("log|F(u,v)| (centred)")
    ax[1, 0].hist(x.ravel(), 128, density=True, alpha=.6, label="input")
    if ref is not None:
        ax[1, 0].hist(ref.ravel(), 128, density=True, alpha=.6, label="reference")
    ax[1, 0].set_yscale("log"); ax[1, 0].legend(); ax[1, 0].set_title(f"histogram, mean {x.mean():.3f} (training scans {TRAIN_MEAN[0]}-{TRAIN_MEAN[1]})")
    c = x.shape[1] // 2
    prof = lambda a: a[:, c - 4:c + 5].mean(1)
    for m, col in [("Noisy input", "0.7"), ("BM3D", "tab:purple"), ("A: U-Net", "tab:blue"), ("C + DC fix", "tab:green")]:
        ax[1, 1].plot(prof(out[m]), color=col, lw=0.9, label=m)
    if ref is not None:
        ax[1, 1].plot(prof(ref), "k", lw=1.4, label="reference")
    ax[1, 1].set_title("A-scan (centre column depth profile)"); ax[1, 1].set_xlabel("depth z (px)"); ax[1, 1].legend(fontsize=8)
    for a in (ax[0, 0], ax[0, 1]):
        a.axis("off")
    fig.tight_layout(); fig.savefig(d / "01_input.png", dpi=130); plt.close(fig)

    for fname, crop in [("02_full.png", False), ("03_zoom.png", True)]:
        nc, nr = 4, int(np.ceil(len(panels) / 4))
        h, w = (rs.stop - rs.start, cs.stop - cs.start) if crop else x.shape
        fig, ax = plt.subplots(nr, nc, figsize=(4.2 * nc, nr * (4.2 * h / w + 0.55)), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for a, (m, y) in zip(ax.ravel(), panels):
            a.imshow(y[rs, cs] if crop else y, cmap="gray", vmin=0, vmax=1)
            a.set_title(lab(m), fontsize=9)
        fig.tight_layout(); fig.savefig(d / fname, dpi=130); plt.close(fig)

    if ref is not None:
        errs = panels[:-1]
        fig, ax = plt.subplots(3, 4, figsize=(16.8, 3 * (4.2 * (rs.stop - rs.start) / (cs.stop - cs.start) + 0.5)), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for a, (m, y) in zip(ax.ravel(), errs):
            im = a.imshow(np.abs(y - ref)[rs, cs], cmap="inferno", vmin=0, vmax=0.4)
            a.set_title(f"|{m} - ref|", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.015)
        fig.savefig(d / "04_error.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    base = ref if ref is not None else x
    rr, pb = radial_profile(base)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    if ref is not None:
        ax[0].semilogy(rr, pb, "k", lw=2, label="Reference")
    for m in ["Noisy input", "Gaussian LPF", "BM3D", "FDFF-classic", "A: U-Net", "C: +FreqSkip+FFTGate"]:
        pr = radial_profile(out[m])[1]
        ax[0].semilogy(rr, pr, lw=1, label=m)
        ax[1].plot(rr, 10 * np.log10(pr / pb), lw=1, label=m)
    ax[0].set_xlabel("normalised radial frequency"); ax[0].legend(fontsize=7); ax[0].set_title("radially averaged power spectrum")
    ax[1].axhline(0, color="k"); ax[1].set_ylim(-40, 20); ax[1].set_xlabel("normalised radial frequency")
    ax[1].set_title(f"dB relative to {'reference' if ref is not None else 'noisy input'}")
    fig.tight_layout(); fig.savefig(d / "05_spectra.png", dpi=130); plt.close(fig)

    ms = [m for m in SHOW if m != "Noisy input"]
    key, other = (("PSNR", "Bias") if ref is not None else ("CNR", "EPI"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    cols = ["tab:gray"] * 6 + ["tab:blue", "tab:orange", "tab:green", "tab:olive"]
    ax[0].barh(ms, df.loc[ms, key], color=cols); ax[0].axvline(df.loc["Noisy input", key], color="k", ls="--", label="noisy input")
    lo = min(df.loc[ms, key].min(), df.loc["Noisy input", key])
    ax[0].set_xlim(lo - 1, df.loc[ms, key].max() + 1); ax[0].set_xlabel(key); ax[0].legend(fontsize=8); ax[0].invert_yaxis()
    ax[1].barh(ms, df.loc[ms, other], color=cols); ax[1].set_xlabel(other); ax[1].invert_yaxis()
    if other == "Bias":
        ax[1].axvline(0, color="k")
    for k, m in enumerate(ms):
        ax[0].text(df.loc[m, key], k, f" {df.loc[m, key]:.2f}", va="center", fontsize=8)
        ax[1].text(df.loc[m, other], k, f" {df.loc[m, other]:+.3f}", va="center", fontsize=8)
    fig.tight_layout(); fig.savefig(d / "06_scores.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--ref", help="optional clean reference, same size")
    ap.add_argument("--human", type=int, choices=range(1, 40), metavar="1..39")
    ap.add_argument("--mouse", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--show", action="store_true", help="open the figures when done")
    a = ap.parse_args()
    if not (a.image or a.human or a.mouse):
        ap.error("give an image path, --human K or --mouse")
    if not a.show:
        matplotlib.use("Agg")
    t0 = time.time()

    stage(1, "Load + normalise to float [0,1] grayscale")
    x, ref, name, ref_desc = load(a)
    h, hit = unseen_proof(x)
    print(f"    shape {x.shape}, mean {x.mean():.3f}, min {x.min():.2f}, max {x.max():.2f}")
    print(f"    reference: {ref_desc or 'none (no-reference metrics only: CNR, ENL, EPI)'}")
    print(f"    md5 {h[:12]}: " + (f"MATCHES {hit.relative_to(DUKE)} -- this image was used by the project!" if hit
                                   else "matches none of the 36 Duke-2013 train/val/test images -> unseen"))
    if not TRAIN_MEAN[0] - 0.03 <= x.mean() <= TRAIN_MEAN[1] + 0.03:
        print(f"    WARNING: mean {x.mean():.3f} is outside the training range {TRAIN_MEAN}: expect network DC bias, watch 'C + DC fix'")

    stage(2, "Frequency analysis of the input")
    E = np.abs(np.fft.fftshift(np.fft.fft2(x - x.mean()))) ** 2
    H, W = x.shape
    yy, xx = np.indices((H, W))
    r = np.sqrt(((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2)
    print(f"    AC energy above normalised radius 0.1: {E[r >= 0.1].sum() / E.sum():.1%} (speckle floor; Duke-2013 scans: 55-68%)")
    print(f"    estimated noise sigma (wavelet MAD): {C.estimate_sigma(x):.3f}")

    p = {}
    for _, row in pd.read_csv(OUT / "params.csv").iterrows():
        p[row["method"]] = {k: v for k, v in row.items() if k != "method" and pd.notna(v)}
    out, sec = run_all(x, x.shape[0] / 450, p)

    stage(7, "Metrics + figures")
    d = ROOT / "demo" / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    df = score(out, sec, x, ref)
    df.round(4).to_csv(d / "metrics.csv")
    figures(out, x, ref, df, d, name)
    io.imsave(d / "input.png", np.round(x * 255).astype(np.uint8), check_contrast=False)
    for m, f in [("BM3D", "bm3d"), ("FDFF-classic", "fdff"), ("A: U-Net", "netA"), ("C + DC fix", "netC_dcfix")]:
        io.imsave(d / f"out_{f}.png", np.round(out[m] * 255).astype(np.uint8), check_contrast=False)
    cols = [c for c in ["PSNR", "SSIM", "Bias", "CNR", "ENL", "EPI", "EPI_ref", "seconds"] if c in df]
    srt = df.sort_values("PSNR", ascending=False) if ref is not None else df
    print(srt[cols].round(3).to_string())
    if ref is not None:
        best = srt.drop("Noisy input").index[0]
        print(f"\n    best PSNR: {best} ({srt.loc[best, 'PSNR']:.2f} dB, +{srt.loc[best, 'PSNR'] - df.loc['Noisy input', 'PSNR']:.2f} dB over input)")
    print(f"\n    done in {time.time() - t0:.0f} s -> {d.relative_to(ROOT)}/ (01_input 02_full 03_zoom 04_error 05_spectra 06_scores, metrics.csv)")
    if a.show:
        import matplotlib.pyplot as plt
        for f in sorted(d.glob("0*.png")):
            plt.figure(f.name, figsize=(14, 8)); plt.imshow(plt.imread(f)); plt.axis("off"); plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
