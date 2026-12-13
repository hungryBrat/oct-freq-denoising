"""Gradio demo: python demo/app.py  ->  http://127.0.0.1:7860"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from skimage import io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import classical as C  # noqa: E402
import metrics as M  # noqa: E402
import thfn  # noqa: E402

SAMPLES = ROOT / "samples"
OUT = ROOT / "outputs"
SPLIT = json.loads((OUT / "split.json").read_text())
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NET_LABEL = {"A": "A: U-Net", "B": "B: +FreqSkip", "C": "C: +FreqSkip+FFTGate"}
NETS = {}
for v in "ABC":
    st = torch.load(OUT / f"ckpt_{v}.pt", map_location=DEV, weights_only=False)
    n = thfn.THFNLite(v).to(DEV).eval()
    n.load_state_dict(st["state"])
    NETS[v] = n
    for _shape in ((192, 384), (450, 900), (450, 450), (128, 256)):
        thfn.infer_full(n, np.zeros(_shape, np.float32), DEV)

HUMANS = sorted((int(p.name.split("_")[1]) for p in SAMPLES.glob("human_*")))
SOURCES = ([f"Duke test {i}" + (" (darkest scan, failure case)" if i == "10" else "") for i in SPLIT["test"]]
           + [f"Unseen human scan {k}" for k in HUMANS] + ["Uploaded image"])


def unit(path):
    a = io.imread(path)
    return (a / np.iinfo(a.dtype).max).astype(np.float32)


def load(src, upload):
    """Returns noisy, reference (or None), description."""
    if src.startswith("Duke"):
        i = src.split()[2]
        d = SAMPLES / f"duke_test_{i}"
        return unit(d / "noisy.png"), unit(d / "ref.png"), f"Duke-2013 pair {i} (reference = registered multi-frame average)"
    if src.startswith("Unseen"):
        k = src.split()[-1]
        d = SAMPLES / f"human_{k}"
        return unit(d / "noisy.png"), unit(d / "ref.png"), f"Human scan {k}: never seen in training or tuning. Reference = mean of 4 *other* frames (noisier than Duke's average)"
    if upload is None:
        raise gr.Error("Upload an image first")
    a = upload.astype(np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    return a / (255.0 if a.max() > 1 else 1.0), None, "Uploaded image (no reference: only no-reference metrics)"


def zoom(img, h=192, w=384):
    H, W = img.shape
    h, w = min(h, H), min(w, W)
    rows = np.convolve(img.mean(1), np.ones(31) / 31, "same")
    rc = int(np.clip(np.argmax(rows), h // 2, H - h // 2))
    cc = W // 2
    cs = slice(max(0, cc - w // 2), max(0, cc - w // 2) + w)
    return slice(rc - h // 2, rc - h // 2 + h), cs


def net(v, x, dc_fix=False):
    y = thfn.infer_full(NETS[v], x, DEV)
    return np.clip(y - y.mean() + x.mean(), 0, 1) if dc_fix else y


def scores(y, ref, noisy):
    rois = M.pick_rois(ref if ref is not None else C.gaussian_lpf(noisy, 30))
    s = dict(ENL=M.enl(y, rois), CNR=M.cnr(y, rois), Bias=np.nan)
    if ref is not None:
        s.update(PSNR=M.psnr(y, ref), SSIM=M.ssim(y, ref), Bias=float((y - ref).mean()))
    return s


def mask(shape, kind, d0, n):
    P, Q = shape
    u = np.fft.fftfreq(P)[:, None] * P
    v = np.fft.fftfreq(Q)[None, :] * Q
    D = np.sqrt(u ** 2 + v ** 2)
    if kind == "Ideal":
        return (D <= d0).astype(float)
    if kind == "Gaussian":
        return np.exp(-D ** 2 / (2 * d0 ** 2))
    return 1 / (1 + (D / d0) ** (2 * n))


def freq_lab(src, upload, kind, mode, d0, n, k):
    noisy, ref, desc = load(src, upload)
    H = mask(noisy.shape, kind, d0, n)
    if mode == "High-pass (1 - H)":
        Hm = 1 - H
    elif mode == "High-boost / unsharp (1 + k(1 - H))":
        Hm = 1 + k * (1 - H)
    else:
        Hm = H
    Fn = np.fft.fft2(noisy)
    y = np.real(np.fft.ifft2(Fn * Hm))
    shown = np.clip(y + 0.5, 0, 1) if mode.startswith("High-pass") else np.clip(y, 0, 1)
    spec = np.log1p(np.abs(np.fft.fftshift(Fn)))
    fig, ax = plt.subplots(2, 3, figsize=(15, 6.5))
    ax[0, 0].imshow(noisy, cmap="gray", vmin=0, vmax=1); ax[0, 0].set_title("Input (noisy B-scan)")
    ax[0, 1].imshow(spec, cmap="magma"); ax[0, 1].contour(np.fft.fftshift(Hm), levels=[0.5 if mode == "Low-pass" else 0.5 + 0.5 * (mode != "High-pass (1 - H)")], colors="cyan", linewidths=0.8)
    ax[0, 1].set_title(f"log|F(u,v)| (centred) + {kind} mask, D0={d0:g}")
    ax[0, 2].imshow(shown, cmap="gray", vmin=0, vmax=1); ax[0, 2].set_title(f"Output: {mode}" + (" (+0.5 offset)" if mode.startswith("High-pass") else ""))
    ax[1, 0].imshow(np.fft.fftshift(Hm), cmap="viridis"); ax[1, 0].set_title("H(u,v) (centred)")
    rs, cs = zoom(noisy)
    if ref is not None:
        ax[1, 1].imshow(np.abs(shown - ref)[rs, cs], cmap="inferno", vmin=0, vmax=0.4); ax[1, 1].set_title("|output - reference| (zoom)")
    else:
        ax[1, 1].imshow(shown[rs, cs], cmap="gray", vmin=0, vmax=1); ax[1, 1].set_title("Output (zoom)")
    c = noisy.shape[1] // 2
    prof = lambda a: a[:, c - 4:c + 5].mean(1)
    ax[1, 2].plot(prof(noisy), color="0.75", lw=0.8, label="noisy")
    if ref is not None:
        ax[1, 2].plot(prof(ref), "k", lw=1.4, label="reference")
    ax[1, 2].plot(prof(shown), "tab:red", lw=1.2, label="output")
    ax[1, 2].set_title("A-scan (depth profile, centre column): layer edges"); ax[1, 2].set_xlabel("depth z (px)"); ax[1, 2].legend(fontsize=8)
    for a in list(ax[0]) + [ax[1, 0], ax[1, 1]]:
        a.axis("off")
    fig.tight_layout()
    s = scores(shown, ref, noisy)
    s0 = scores(noisy, ref, noisy)
    txt = f"**{desc}**\n\n" + _fmt_row("noisy input", s0) + _fmt_row("output", s)
    return fig, txt


def _fmt_row(name, s):
    parts = [f"{k} {v:.3f}" if k in ("SSIM", "Bias") else f"{k} {v:.2f}" for k, v in s.items() if not (isinstance(v, float) and np.isnan(v))]
    return f"- **{name}**: " + " · ".join(parts) + "\n"


METHODS = ["Gaussian LPF", "Butterworth LPF", "Wavelet BayesShrink", "NLM", "BM3D", "FDFF-classic",
           "A: U-Net", "B: +FreqSkip", "C: +FreqSkip+FFTGate"]


def run_methods(x, methods, dc_fix, scale):
    out, times = {}, {}
    nlm_cache = bm_cache = None
    for m in methods:
        t = time.time()
        if m == "Gaussian LPF":
            out[m] = C.gaussian_lpf(x, 30 * scale)
        elif m == "Butterworth LPF":
            out[m] = C.butterworth_lpf(x, 40 * scale)
        elif m == "Wavelet BayesShrink":
            out[m] = C.wavelet_bayes(x, 2.0)
        elif m == "NLM":
            out[m] = nlm_cache = C.nlm(x, 1.0)
        elif m == "BM3D":
            out[m] = bm_cache = C.bm3d(x, 0.16)
        elif m == "FDFF-classic":
            bm_cache = C.bm3d(x, 0.16) if bm_cache is None else bm_cache
            nlm_cache = C.nlm(x, 1.0) if nlm_cache is None else nlm_cache
            out[m] = C.fdff_classic(x, bm_cache, nlm_cache, 0.25, 0.0)
        else:
            v = m[0]
            out[m] = net(v, x, dc_fix)
            if DEV == "cuda":
                torch.cuda.synchronize()
        times[m] = time.time() - t
    return out, times


def shootout(src, upload, methods, region, dc_fix, progress=gr.Progress()):
    noisy, ref, desc = load(src, upload)
    scale = 1.0
    if region.startswith("Zoom"):
        rs, cs = zoom(noisy)
        noisy = noisy[rs, cs]
        ref = ref[rs, cs] if ref is not None else None
        scale = noisy.shape[0] / 450
    progress(0.1, desc="running methods")
    out, times = run_methods(noisy, methods, dc_fix, scale)
    panels = [("Noisy input", noisy)] + [(m + (" + DC fix" if dc_fix and m[1] == ":" else ""), out[m]) for m in methods]
    if ref is not None:
        panels.append(("Reference", ref))
    nc = 4
    nr = int(np.ceil(len(panels) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(4.2 * nc, 4.2 * nr * noisy.shape[0] / noisy.shape[1] + 0.6 * nr), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, (name, img) in zip(ax.ravel(), panels):
        a.imshow(img, cmap="gray", vmin=0, vmax=1)
        t = name
        if ref is not None and name not in ("Reference",):
            t += f"\n{M.psnr(img, ref):.2f} dB"
        a.set_title(t, fontsize=9)
    fig.tight_layout()
    rows = []
    for name, img in [("Noisy input", noisy)] + [(m, out[m]) for m in methods]:
        s = scores(img, ref, noisy)
        rows.append([name] + [round(s.get(k, np.nan), 3) for k in ("PSNR", "SSIM", "CNR", "ENL", "Bias")]
                    + [round(times.get(name, 0.0), 3)])
    efig = None
    if ref is not None:
        errs = [("Noisy input", noisy)] + [(m, out[m]) for m in methods]
        efig, ax = plt.subplots(int(np.ceil(len(errs) / 4)), 4, figsize=(16, 2.2 * int(np.ceil(len(errs) / 4)) * (noisy.shape[0] / noisy.shape[1]) * 2 + 0.5), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for a, (name, img) in zip(ax.ravel(), errs):
            im = a.imshow(np.abs(img - ref), cmap="inferno", vmin=0, vmax=0.4)
            a.set_title(f"|{name} - ref|", fontsize=9)
        efig.colorbar(im, ax=ax, fraction=0.02)
    return fig, rows, efig, f"**{desc}** · region: {region} · shape {noisy.shape}"


def inside(src, upload, variant):
    noisy, ref, desc = load(src, upload)
    rs, cs = zoom(noisy, 128, 256)
    x = noisy[rs, cs]
    nt = NETS[variant]
    cap = {}
    hs = [nt.s[0].register_forward_hook(lambda m, i, o: cap.__setitem__("skip_in", i[0].detach()))]
    if nt.g is not None:
        hs.append(nt.g[0].register_forward_hook(lambda m, i, o: cap.__setitem__("gate_in", i[0].detach())))
    with torch.no_grad():
        nt(torch.from_numpy(np.ascontiguousarray(x))[None, None].to(DEV))
    for h in hs:
        h.remove()
    f = cap["skip_in"]
    low = F.interpolate(F.avg_pool2d(f, 2), size=f.shape[-2:], mode="bilinear", align_corners=False)
    high = f - low
    ch = int(torch.argmax(high.pow(2).mean((0, 2, 3))))
    rows = 2 if nt.g is not None else 1
    fig, ax = plt.subplots(rows, 4, figsize=(17, 2.6 * rows + 0.6), squeeze=False)
    ax[0, 0].imshow(x, cmap="gray", vmin=0, vmax=1); ax[0, 0].set_title("input crop")
    for a, t, im in [(ax[0, 1], f"level-1 feature F (ch {ch})", f[0, ch]), (ax[0, 2], "F_low = Up(AvgPool(F))", low[0, ch]),
                     (ax[0, 3], "F_high = F - F_low  (detail lost by pooling)", high[0, ch])]:
        a.imshow(im.cpu().numpy(), cmap="gray"); a.set_title(t, fontsize=9)
    txt = (f"**FreqSkip (level 1, {f.shape[1]} channels).** Energy share of the high band across channels: "
           f"{float(high.pow(2).sum() / (high.pow(2).sum() + low.pow(2).sum())):.1%}. "
           "Both bands are concatenated and fused by a 3x3 conv + time FiLM before going across the skip.\n\n")
    if nt.g is not None:
        g = nt.g[0]
        with torch.no_grad():
            Z = torch.fft.rfft2(g.inp(cap["gate_in"]), norm="ortho")
            z = torch.cat([Z.real, Z.imag], 1)
            e = nt.tmlp(thfn.t_embed(torch.ones(1, dtype=torch.long, device=DEV)))
            w = torch.sigmoid(g.gate(z) + g.temb(e)[:, :, None, None])[0]
        c = w.shape[0] // 2
        wr = w[:c].mean(0).cpu().numpy()
        spec = np.log1p(Z[0].abs().mean(0).cpu().numpy())
        Hh, Wh = wr.shape
        ry, rx = Hh // 6, Wh // 3
        win = lambda a: np.fft.fftshift(a, axes=0)[Hh // 2 - ry:Hh // 2 + ry, :rx]
        ext = [0, rx / (2 * (Wh - 1)), ry / Hh, -ry / Hh]
        ax[1, 0].imshow(win(spec), cmap="magma", aspect="auto", extent=ext); ax[1, 0].set_title("log mean |FFT(features)|, low-freq window", fontsize=9)
        im = ax[1, 1].imshow(win(wr), cmap="viridis", aspect="auto", extent=ext); ax[1, 1].set_title("learned gate G(u,v), low-freq window (DC at top-left edge centre)", fontsize=9)
        fig.colorbar(im, ax=ax[1, 1], fraction=0.04)
        for a in (ax[1, 0], ax[1, 1]):
            a.set_xlabel("kx (cycles/px)"); a.set_ylabel("ky")
        ky = np.fft.fftshift(np.fft.fftfreq(Hh))
        ax[1, 2].plot(ky, np.fft.fftshift(wr[:, 0]), label="along ky (kx=0)")
        ax[1, 2].plot(np.linspace(0, 0.5, Wh), wr[0], label="along kx (ky=0)")
        ax[1, 2].set_ylim(0, 1); ax[1, 2].legend(fontsize=8); ax[1, 2].set_title("gate value vs frequency", fontsize=9)
        ax[1, 2].set_xlabel("frequency (cycles/px)")
        ax[1, 3].axis("off")
        dc = float(w[:c, 0, 0].mean())
        txt += (f"**FFT gate (encoder level 1).** Gate at DC (u=v=0) = {dc:.2f}; mean gate elsewhere = {float(wr.mean()):.2f}. "
                "The gate is computed *from the spectrum itself*, DC included, so a darker scan changes how the DC "
                "and near-DC terms are reweighted. A classical filter has H(0,0) = 1 fixed, so it cannot shift brightness. "
                "This is the mechanism behind the image-10 failure.")
    for a in ax[0]:
        a.axis("off")
    fig.tight_layout()
    return fig, txt


def stress(src, upload, gain, offset, sigma, dc_fix, use_bm3d):
    noisy, ref, desc = load(src, upload)
    if ref is None:
        raise gr.Error("Stress test needs a reference: pick a Duke or human scan")
    rs, cs = zoom(noisy)
    x, r = noisy[rs, cs], ref[rs, cs]
    rng = np.random.default_rng(0)
    x = np.clip(gain * x + offset + sigma * rng.standard_normal(x.shape), 0, 1).astype(np.float32)
    r = np.clip(gain * r + offset, 0, 1)
    methods = ["Gaussian LPF", "NLM"] + (["BM3D"] if use_bm3d else []) + ["A: U-Net", "B: +FreqSkip", "C: +FreqSkip+FFTGate"]
    out, _ = run_methods(x, methods, dc_fix, x.shape[0] / 450)
    ps = [M.psnr(out[m], r) for m in methods]
    bs = [float((out[m] - r).mean()) for m in methods]
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.6))
    col = ["tab:gray"] * (len(methods) - 3) + ["tab:blue", "tab:orange", "tab:green"]
    ax[0].barh(methods, ps, color=col); ax[0].axvline(M.psnr(x, r), color="k", ls="--", label="noisy input"); ax[0].set_xlabel("PSNR (dB)")
    ax[0].set_xlim(min(ps + [M.psnr(x, r)]) - 1, max(ps) + 1); ax[0].legend(fontsize=8); ax[0].invert_yaxis()
    ax[1].barh(methods, bs, color=col); ax[1].axvline(0, color="k"); ax[1].set_xlabel("mean bias (output - reference)"); ax[1].invert_yaxis()
    for k, (p, b) in enumerate(zip(ps, bs)):
        ax[0].text(p, k, f" {p:.2f}", va="center", fontsize=8)
        ax[1].text(b, k, f" {b:+.3f}", va="center", fontsize=8)
    fig.tight_layout()
    pics = [("input (after shift + noise)", x)] + [(m, out[m]) for m in methods] + [("reference (shifted)", r)]
    f2, ax2 = plt.subplots(2, 4, figsize=(17, 4.6))
    for a in ax2.ravel():
        a.axis("off")
    for a, (n_, im) in zip(ax2.ravel(), pics):
        a.imshow(im, cmap="gray", vmin=0, vmax=1); a.set_title(n_, fontsize=9)
    f2.tight_layout()
    return fig, f2, (f"**{desc}** · gain {gain:.2f}, offset {offset:+.2f}, extra noise σ {sigma:.2f}. "
                     "Gain/offset are applied to input *and* reference, so a perfect denoiser follows them; "
                     "classical filters keep DC by construction, the networks have to have learned it.")


with gr.Blocks(title="OCT speckle reduction: frequency-domain demo") as app:
    gr.Markdown("# Frequency-domain feature fusion for OCT speckle reduction\n"
                "EEE F435 Project 28 · THFN-OCT frequency modules vs a classical frequency-domain ladder · Duke-2013 SD-OCT")
    with gr.Row():
        src = gr.Dropdown(SOURCES, value=SOURCES[0], label="Image")
        upload = gr.Image(type="numpy", label="Upload (select 'Uploaded image')", height=140)
    with gr.Tab("1 · Frequency lab"):
        with gr.Row():
            kind = gr.Radio(["Ideal", "Gaussian", "Butterworth"], value="Gaussian", label="Filter")
            mode = gr.Radio(["Low-pass", "High-pass (1 - H)", "High-boost / unsharp (1 + k(1 - H))"], value="Low-pass", label="Mode")
        with gr.Row():
            d0 = gr.Slider(2, 150, value=30, step=1, label="D0 (cutoff, cycles per image)")
            n = gr.Slider(1, 10, value=2, step=1, label="Butterworth order n")
            k = gr.Slider(0, 3, value=1, step=0.1, label="boost k")
        f1 = gr.Plot()
        m1 = gr.Markdown()
        ins = [src, upload, kind, mode, d0, n, k]
        for c in ins:
            c.change(freq_lab, ins, [f1, m1])
    with gr.Tab("2 · Method shootout"):
        with gr.Row():
            meth = gr.CheckboxGroup(METHODS, value=["Gaussian LPF", "NLM", "BM3D", "A: U-Net", "C: +FreqSkip+FFTGate"], label="Methods")
        with gr.Row():
            region = gr.Radio(["Zoom (retina band, 192x384)", "Full B-scan"], value="Zoom (retina band, 192x384)", label="Region (BM3D on a full scan takes about 35 s)")
            dc = gr.Checkbox(False, label="DC fix for networks: output mean := input mean (post-submission finding)")
            go = gr.Button("Run", variant="primary")
        m2 = gr.Markdown()
        f2 = gr.Plot()
        tbl = gr.Dataframe(headers=["method", "PSNR", "SSIM", "CNR", "ENL", "Bias", "seconds"], label="Metrics (vs reference)")
        f2e = gr.Plot()
        go.click(shootout, [src, upload, meth, region, dc], [f2, tbl, f2e, m2])
    with gr.Tab("3 · Inside the network"):
        var = gr.Radio(["B", "C"], value="C", label="Variant (B = FreqSkip, C = FreqSkip + FFT gate)")
        go3 = gr.Button("Show internals", variant="primary")
        f3 = gr.Plot()
        m3 = gr.Markdown()
        go3.click(inside, [src, upload, var], [f3, m3])
    with gr.Tab("4 · Stress test (DC bias)"):
        with gr.Row():
            gain = gr.Slider(0.5, 1.4, value=1.0, step=0.05, label="intensity gain")
            off = gr.Slider(-0.15, 0.15, value=0.0, step=0.01, label="intensity offset")
            sig = gr.Slider(0, 0.15, value=0.0, step=0.01, label="extra Gaussian noise σ")
        with gr.Row():
            dc4 = gr.Checkbox(False, label="DC fix for networks")
            bm4 = gr.Checkbox(False, label="include BM3D (about 7 s)")
            go4 = gr.Button("Run", variant="primary")
        m4 = gr.Markdown()
        f4 = gr.Plot()
        f4b = gr.Plot()
        go4.click(stress, [src, upload, gain, off, sig, dc4, bm4], [f4, f4b, m4])
    app.load(freq_lab, ins, [f1, m1])

if __name__ == "__main__":
    app.queue().launch()
