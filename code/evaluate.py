"""Classical ladder (tuned on val only), network inference, metrics, tables, figures and statistics."""
import itertools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import classical as C
import metrics as M

ORDER = ["Noisy input", "Gaussian LPF", "Butterworth LPF", "Wavelet BayesShrink", "NLM", "BM3D",
         "Unsharp mask", "FDFF-classic", "A: U-Net", "B: +FreqSkip", "C: +FreqSkip+FFTGate"]
NET_NAMES = {"A": "A: U-Net", "B": "B: +FreqSkip", "C": "C: +FreqSkip+FFTGate"}


def _apply(args):
    name, img, p = args
    if name == "BM3D":
        return C.bm3d(img, p["sigma"], p["domain"])
    if name == "Unsharp mask":
        return C.unsharp(img, p["amount"])
    return C.FUNCS[name](img, p[C.GRIDS[name][0]])


def _pmap(jobs, workers=5):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_apply, jobs))


def tune(pairs, split):
    val = split["val"]
    rows, best = [], {}
    for name, (key, grid) in C.GRIDS.items():
        domains = ["raw", "log"] if name == "BM3D" else [None]
        cands = [dict({key: g}, **({"domain": d} if d else {})) for d in domains for g in grid]
        outs = _pmap([(name, pairs[i][0], p) for p in cands for i in val])
        scores = []
        for k, p in enumerate(cands):
            s = np.mean([M.psnr(outs[k * len(val) + j], pairs[i][1]) for j, i in enumerate(val)])
            scores.append(s)
            rows.append(dict(method=name, **p, val_psnr=round(s, 3)))
        best[name] = cands[int(np.argmax(scores))]
        print(f"tuned {name}: {best[name]} -> {max(scores):.2f} dB", flush=True)
    best["Unsharp mask"] = {"amount": 1.0}
    nlm_val = {i: C.nlm(pairs[i][0], best["NLM"]["h_mult"]) for i in val}
    bm_val = {i: C.bm3d(pairs[i][0], best["BM3D"]["sigma"], best["BM3D"]["domain"]) for i in val}
    fs = []
    for w, k in itertools.product(C.FDFF_GRID["w"], C.FDFF_GRID["k"]):
        s = np.mean([M.psnr(C.fdff_classic(pairs[i][0], bm_val[i], nlm_val[i], w, k), pairs[i][1]) for i in val])
        fs.append((s, w, k))
        rows.append(dict(method="FDFF-classic", w=w, k=k, val_psnr=round(s, 3)))
    s, w, k = max(fs)
    best["FDFF-classic"] = {"w": w, "k": k}
    print(f"tuned FDFF-classic: w={w} k={k} -> {s:.2f} dB", flush=True)
    return best, pd.DataFrame(rows)


def run_classical(pairs, split, out):
    best, grid = tune(pairs, split)
    grid.to_csv(out / "tuning_grid.csv", index=False)
    pd.DataFrame([dict(method=m, **p) for m, p in best.items()]).to_csv(out / "params.csv", index=False)
    test = split["test"]
    res, runtime = {}, {}
    for name in ["Gaussian LPF", "Butterworth LPF", "Wavelet BayesShrink", "NLM", "BM3D", "Unsharp mask"]:
        t = time.time()
        _apply((name, pairs[test[0]][0], best[name]))
        runtime[name] = time.time() - t
        outs = _pmap([(name, pairs[i][0], best[name]) for i in test])
        res[name] = dict(zip(test, outs))
    t = time.time()
    p = best["FDFF-classic"]
    res["FDFF-classic"] = {i: C.fdff_classic(pairs[i][0], res["BM3D"][i], res["NLM"][i], p["w"], p["k"]) for i in test}
    runtime["FDFF-classic"] = runtime["BM3D"] + runtime["NLM"] + (time.time() - t) / len(test)
    np.savez_compressed(out / "classical_outputs.npz",
                        **{f"{m}|{i}": res[m][i].astype(np.float32) for m in res for i in test})
    pd.Series(runtime, name="sec_per_image").to_csv(out / "classical_runtime.csv")
    print("classical done", flush=True)


def _net_outputs(pairs, split, out):
    import torch
    import thfn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res, info = {}, {}
    for v, name in NET_NAMES.items():
        ck = out / f"ckpt_{v}.pt"
        if not ck.exists():
            continue
        state = torch.load(ck, map_location=dev, weights_only=False)
        net = thfn.THFNLite(v).to(dev).eval()
        net.load_state_dict(state["state"])
        thfn.infer_full(net, pairs[split["test"][0]][0], dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        res[name] = {i: thfn.infer_full(net, pairs[i][0], dev) for i in split["test"]}
        if dev == "cuda":
            torch.cuda.synchronize()
        info[name] = dict(params=thfn.n_params(net), sec_per_image=(time.time() - t) / len(split["test"]),
                          best_step=state["step"], best_val_psnr=state["val_psnr"])
    return res, info


def radial_profile(img):
    P = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    H, W = img.shape
    yy, xx = np.indices((H, W))
    r = np.sqrt(((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2)
    bins = np.linspace(0, 1, 61)
    idx = np.digitize(r.ravel(), bins)
    prof = np.array([P.ravel()[idx == k].mean() for k in range(1, len(bins))])
    return 0.5 * (bins[1:] + bins[:-1]), prof


def band_error(x, ref, cut=0.1):
    E = np.fft.fftshift(np.fft.fft2(x - ref))
    H, W = x.shape
    yy, xx = np.indices((H, W))
    r = np.sqrt(((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2)
    e = np.abs(E) ** 2 / (H * W) ** 2
    return e[r < cut].sum(), e[r >= cut].sum()


def zoom_box(ref, h=120, w=240):
    rows = ref.mean(axis=1)
    rc = int(np.clip(np.argmax(np.convolve(rows, np.ones(31) / 31, "same")), h // 2, ref.shape[0] - h // 2))
    cc = ref.shape[1] // 2
    return slice(rc - h // 2, rc + h // 2), slice(cc - w // 2, cc + w // 2)


def run_eval(pairs, split, out):
    test = split["test"]
    z = np.load(out / "classical_outputs.npz")
    res = {"Noisy input": {i: pairs[i][0] for i in test}}
    for key in z.files:
        m, i = key.split("|")
        res.setdefault(m, {})[i] = z[key]
    net_res, net_info = _net_outputs(pairs, split, out)
    res.update(net_res)
    methods = [m for m in ORDER if m in res]

    rows = []
    for i in test:
        noisy, ref = pairs[i]
        rois = M.pick_rois(ref)
        for m in methods:
            le, he = band_error(res[m][i], ref)
            rows.append(dict(image=i, method=m, **M.all_metrics(res[m][i], ref, noisy, rois),
                             err_low=le, err_high=he))
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    rows.clear()
    for i in test:
        rows.append(dict(image=i, CNR_ref=M.cnr(pairs[i][1], M.pick_rois(pairs[i][1])),
                         ENL_ref=M.enl(pairs[i][1], M.pick_rois(pairs[i][1])),
                         EPI_ref_img=M.epi(pairs[i][1], pairs[i][0])))
    pd.DataFrame(rows).to_csv(out / "reference_speckle_metrics.csv", index=False)
    pd.DataFrame([dict(image=i, set=s, ref_mean=float(pairs[i][1].mean()), noisy_mean=float(pairs[i][0].mean()))
                  for s in ("train", "val", "test") for i in split[s]]).to_csv(out / "image_stats.csv", index=False)

    cols = ["PSNR", "SSIM", "CNR", "ENL", "EPI", "EPI_ref"]
    g = df.groupby("method", sort=False)[cols]
    summ = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_std")], axis=1).loc[methods]
    summ.to_csv(out / "summary.csv")
    band = df.groupby("method", sort=False)[["err_low", "err_high"]].mean().loc[methods]
    band.to_csv(out / "band_error.csv")

    rt = pd.read_csv(out / "classical_runtime.csv", index_col=0)["sec_per_image"].to_dict()
    info = [dict(method=m, params=0, sec_per_image=rt.get(m, 0.0), device="CPU") for m in methods
            if m in rt]
    info += [dict(method=m, **v, device="GPU") for m, v in net_info.items()]
    pd.DataFrame(info).to_csv(out / "runtime_params.csv", index=False)

    piv = df.pivot(index="image", columns="method", values="PSNR")
    tests = []
    pairs_to_test = [("C: +FreqSkip+FFTGate", "A: U-Net"), ("C: +FreqSkip+FFTGate", "BM3D"),
                     ("B: +FreqSkip", "A: U-Net"), ("C: +FreqSkip+FFTGate", "B: +FreqSkip"),
                     ("FDFF-classic", "BM3D"), ("A: U-Net", "BM3D")]
    for a, b in pairs_to_test:
        if a in piv and b in piv:
            d = piv[a] - piv[b]
            p = wilcoxon(piv[a], piv[b]).pvalue
            tests.append(dict(comparison=f"{a} vs {b}", mean_diff_dB=d.mean(), wins=int((d > 0).sum()),
                              n=len(d), p_two_sided=p))
    pd.DataFrame(tests).to_csv(out / "wilcoxon.csv", index=False)

    _figures(pairs, split, res, methods, out)
    print(summ.round(3).to_string())
    print(pd.DataFrame(tests).round(4).to_string())


def _figures(pairs, split, res, methods, out):
    test = split["test"]
    i = test[0]
    noisy, ref = pairs[i]
    show = [m for m in ["Noisy input", "BM3D", "FDFF-classic", "A: U-Net", "B: +FreqSkip",
                        "C: +FreqSkip+FFTGate"] if m in res]
    imgs = {m: res[m][i] for m in show}
    imgs["Reference (average)"] = ref
    names = list(imgs)
    rs, cs = zoom_box(ref)

    fig, ax = plt.subplots(2, len(names), figsize=(2.6 * len(names), 2.9))
    for k, n in enumerate(names):
        ax[0, k].imshow(imgs[n], cmap="gray", vmin=0, vmax=1)
        ax[0, k].add_patch(plt.Rectangle((cs.start, rs.start), cs.stop - cs.start, rs.stop - rs.start,
                                         fill=False, ec="yellow", lw=0.8))
        ax[0, k].set_title(n, fontsize=8)
        ax[1, k].imshow(imgs[n][rs, cs], cmap="gray", vmin=0, vmax=1)
        for a in ax[:, k]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(out / "fig_grid.png", dpi=200); plt.close(fig)

    ladder = [m for m in ["Gaussian LPF", "Butterworth LPF", "Wavelet BayesShrink", "NLM", "BM3D",
                          "Unsharp mask"] if m in res]
    fig, ax = plt.subplots(1, len(ladder), figsize=(2.6 * len(ladder), 1.7))
    for k, m in enumerate(ladder):
        ax[k].imshow(res[m][i][rs, cs], cmap="gray", vmin=0, vmax=1)
        ax[k].set_title(f"{m}\n{M.psnr(res[m][i], ref):.2f} dB", fontsize=8); ax[k].axis("off")
    fig.tight_layout(); fig.savefig(out / "fig_ladder.png", dpi=200); plt.close(fig)

    errs = [m for m in show]
    nc = (len(errs) + 1) // 2
    fig, ax = plt.subplots(2, nc, figsize=(3.2 * nc, 3.6))
    ax = ax.ravel()
    for a in ax:
        a.axis("off")
    for k, m in enumerate(errs):
        e = np.abs(res[m][i] - ref)[rs, cs]
        im = ax[k].imshow(e, cmap="inferno", vmin=0, vmax=0.4)
        ax[k].set_title(f"|{m} - ref|", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.015)
    fig.savefig(out / "fig_error.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    spec_m = [m for m in ["Noisy input", "Gaussian LPF", "BM3D", "FDFF-classic", "A: U-Net",
                          "C: +FreqSkip+FFTGate"] if m in res]
    rr, pref = None, []
    for j in test:
        rr, p = radial_profile(pairs[j][1]); pref.append(p)
    pref = np.mean(pref, 0)
    ax[0].semilogy(rr, pref, "k", lw=2, label="Reference")
    for m in spec_m:
        prof = np.mean([radial_profile(res[m][j])[1] for j in test], 0)
        ax[0].semilogy(rr, prof, lw=1, label=m)
        ax[1].plot(rr, 10 * np.log10(prof / pref), lw=1, label=m)
    ax[0].set_xlabel("normalised radial frequency"); ax[0].set_ylabel("power"); ax[0].legend(fontsize=7)
    ax[0].set_title("Radially averaged power spectrum (mean of test images)", fontsize=9)
    ax[1].axhline(0, color="k", lw=1); ax[1].set_ylim(-40, 20); ax[1].set_xlabel("normalised radial frequency")
    ax[1].set_ylabel("dB relative to reference"); ax[1].set_title("Spectral excess (+) / deficit (-)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig_spectra.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for v, c in zip("ABC", ["tab:blue", "tab:orange", "tab:green"]):
        f = out / f"train_{v}.csv"
        if f.exists():
            t = pd.read_csv(f)
            ax.plot(t["step"], t["val_psnr"], color=c, label=NET_NAMES[v])
            noisy_v = t["val_psnr_noisy"].iloc[0]
    ax.axhline(noisy_v, color="gray", ls="--", label="noisy input")
    ax.set_xlabel("training step (batch 16, 128 px)"); ax.set_ylabel("val PSNR (dB)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "fig_train.png", dpi=200); plt.close(fig)
