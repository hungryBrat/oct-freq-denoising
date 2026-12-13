"""Classical frequency-domain ladder + FDFF-classic wavelet fusion. Every method maps a [0,1] image to [0,1]."""
import numpy as np
import pywt
import bm3d as _bm3d
from skimage.restoration import denoise_wavelet, denoise_nl_means, estimate_sigma
from skimage.filters import unsharp_mask


def fft_filter(img, d0, kind="gauss", n=2):
    P, Q = img.shape
    u = np.fft.fftfreq(P)[:, None] * P
    v = np.fft.fftfreq(Q)[None, :] * Q
    D = np.sqrt(u ** 2 + v ** 2)
    H = np.exp(-D ** 2 / (2 * d0 ** 2)) if kind == "gauss" else 1 / (1 + (D / d0) ** (2 * n))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * H))


def gaussian_lpf(img, d0):
    return np.clip(fft_filter(img, d0, "gauss"), 0, 1)


def butterworth_lpf(img, d0):
    return np.clip(fft_filter(img, d0, "butter", n=2), 0, 1)


def wavelet_bayes(img, scale):
    s = estimate_sigma(img) * scale
    return np.clip(denoise_wavelet(img, sigma=s, wavelet="sym4", mode="soft", method="BayesShrink",
                                   wavelet_levels=4, rescale_sigma=True), 0, 1)


def nlm(img, h_mult):
    s = estimate_sigma(img)
    return np.clip(denoise_nl_means(img, h=h_mult * s, sigma=s, patch_size=7, patch_distance=11,
                                    fast_mode=True), 0, 1)


def _to_log(x):
    return np.log1p(255 * x) / np.log1p(255)


def _from_log(y):
    return np.expm1(np.clip(y, 0, 1) * np.log1p(255)) / 255


def bm3d(img, sigma, domain="raw"):
    if domain == "log":
        return np.clip(_from_log(_bm3d.bm3d(_to_log(img), sigma_psd=sigma)), 0, 1)
    return np.clip(_bm3d.bm3d(img, sigma_psd=sigma), 0, 1)


def unsharp(img, amount=1.0):
    return np.clip(unsharp_mask(img, radius=2, amount=amount), 0, 1)


def _soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0)


def fdff_classic(noisy, smooth, light, w, k, wavelet="sym4", level=2):
    """Approximation band from the strong smoother (BM3D); each detail band =
    soft(w*d_light + (1-w)*d_smooth, k*sigma_band), sigma_band from the noisy band's MAD."""
    cs = pywt.wavedec2(smooth, wavelet, level=level)
    cl = pywt.wavedec2(light, wavelet, level=level)
    cn = pywt.wavedec2(noisy, wavelet, level=level)
    out = [cs[0]]
    for ds, dl, dn in zip(cs[1:], cl[1:], cn[1:]):
        bands = []
        for a, b, c in zip(ds, dl, dn):
            sb = np.median(np.abs(c)) / 0.6745
            bands.append(_soft(w * b + (1 - w) * a, k * sb))
        out.append(tuple(bands))
    y = pywt.waverec2(out, wavelet)[: noisy.shape[0], : noisy.shape[1]]
    return np.clip(y, 0, 1)


GRIDS = {
    "Gaussian LPF": ("d0", [5, 8, 12, 16, 20, 30, 40, 60]),
    "Butterworth LPF": ("d0", [5, 8, 12, 16, 20, 30, 40, 60]),
    "Wavelet BayesShrink": ("scale", [1.0, 2.0, 3.0, 4.0, 6.0]),
    "NLM": ("h_mult", [0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0]),
    "BM3D": ("sigma", [0.08, 0.12, 0.16, 0.20, 0.25]),
}

FUNCS = {
    "Gaussian LPF": gaussian_lpf,
    "Butterworth LPF": butterworth_lpf,
    "Wavelet BayesShrink": wavelet_bayes,
    "NLM": nlm,
}

FDFF_GRID = {"w": [0.0, 0.25, 0.5, 0.75, 1.0], "k": [0.0, 0.5, 1.0, 2.0]}
