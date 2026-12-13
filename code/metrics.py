"""Full-reference (PSNR, SSIM) and OCT speckle metrics (CNR, ENL, EPI) on fixed reference-derived ROIs."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.ndimage import uniform_filter

ROI = 32


def psnr(x, ref):
    return peak_signal_noise_ratio(np.clip(ref, 0, 1), np.clip(x, 0, 1), data_range=1)


def ssim(x, ref, full=False):
    return structural_similarity(np.clip(ref, 0, 1), np.clip(x, 0, 1), data_range=1,
                                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False, full=full)


def pick_rois(ref, n_sig=3, size=ROI):
    """Signal ROIs = the n_sig brightest non-overlapping windows of the reference (retinal layers);
    background ROI = the darkest window in the vitreous above the retina. Fixed per image, shared by all methods."""
    H, W = ref.shape
    m = uniform_filter(ref.astype(np.float64), size)
    h0, h1 = size // 2, H - size // 2
    w0, w1 = size // 2, W - size // 2
    valid = np.full_like(m, -np.inf)
    valid[h0:h1, w0:w1] = m[h0:h1, w0:w1]
    sig = []
    work = valid.copy()
    for _ in range(n_sig):
        r, c = np.unravel_index(np.argmax(work), work.shape)
        sig.append((r - size // 2, c - size // 2))
        work[max(0, r - 2 * size):r + 2 * size, max(0, c - 2 * size):c + 2 * size] = -np.inf
    top = min(r for r, _ in sig)
    region = valid[:max(h0 + 1, top - size), :].copy()
    region[np.isinf(region)] = np.inf
    region[:h0, :] = np.inf
    if np.all(np.isinf(region)):
        region = np.where(np.isinf(valid), np.inf, m)
    r, c = np.unravel_index(np.argmin(region), region.shape)
    return sig, (r - size // 2, c - size // 2)


def _patch(x, rc, size=ROI):
    r, c = rc
    return x[r:r + size, c:c + size].astype(np.float64)


def cnr(x, rois):
    sig, bg = rois
    b = _patch(x, bg)
    vals = []
    for s in sig:
        p = _patch(x, s)
        d = max(p.mean() - b.mean(), 1e-12)
        vals.append(10 * np.log10(d / np.sqrt(p.var() + b.var() + 1e-12)))
    return float(np.mean(vals))


def enl(x, rois):
    b = _patch(x, rois[1])
    return float(b.mean() ** 2 / (b.var() + 1e-12))


def epi(x, noisy):
    """Axial edge-preservation index: sum|d/dz output| / sum|d/dz noisy| (lower = more edge/speckle removed)."""
    dx = np.abs(np.diff(x.astype(np.float64), axis=0)).sum()
    dn = np.abs(np.diff(noisy.astype(np.float64), axis=0)).sum()
    return float(dx / dn)


def epi_ref(x, ref):
    """Edge correlation with the reference (Sattar-style EPI) on LoG(sigma=2) maps, so it scores
    layer-scale edges rather than pixel-scale texture. 1 = edges match the reference."""
    from scipy.ndimage import gaussian_laplace
    a, b = gaussian_laplace(x.astype(np.float64), 2), gaussian_laplace(ref.astype(np.float64), 2)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def all_metrics(x, ref, noisy, rois):
    x = np.clip(x, 0, 1)
    return dict(PSNR=psnr(x, ref), SSIM=ssim(x, ref), CNR=cnr(x, rois), ENL=enl(x, rois),
                EPI=epi(x, noisy), EPI_ref=epi_ref(x, ref), Bias=float((x - ref).mean()))
