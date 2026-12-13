"""THFN-lite: the frequency modules of THFN-OCT (FreqSkip, simplified FFTA, Fuse_T) in a 3-level U-Net."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

TDIM = 64


def t_embed(t, dim=TDIM):
    f = torch.exp(-math.log(1e4) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Linear(TDIM, 2 * cout)

    def forward(self, x, e):
        x = F.gelu(self.c1(x))
        g, b = self.film(e)[:, :, None, None].chunk(2, dim=1)
        return F.gelu(self.c2(x * (1 + g) + b))


class FreqSkip(nn.Module):
    """Eq. 11: low = Up(AvgPool(F)), high = F - low; both bands -> conv -> Fuse_T (FiLM by time code)."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(2 * c, c, 3, padding=1)
        self.film = nn.Linear(TDIM, 2 * c)

    def forward(self, x, e):
        low = F.interpolate(F.avg_pool2d(x, 2), size=x.shape[-2:], mode="bilinear", align_corners=False)
        y = self.conv(torch.cat([x - low, low], dim=1))
        g, b = self.film(e)[:, :, None, None].chunk(2, dim=1)
        return y * (1 + g) + b


class FFTGate(nn.Module):
    """Simplified FFTA: time-aware sigmoid gate on the real/imag spectrum + depthwise spatial path."""

    def __init__(self, c):
        super().__init__()
        self.inp = nn.Conv2d(c, c, 3, padding=1)
        self.gate = nn.Sequential(nn.Conv2d(2 * c, 2 * c, 1), nn.GELU(), nn.Conv2d(2 * c, 2 * c, 1))
        self.temb = nn.Linear(TDIM, 2 * c)
        self.dw = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.Conv2d(c, c, 1))

    def forward(self, x, e):
        H, W = x.shape[-2:]
        X = torch.fft.rfft2(self.inp(x), norm="ortho")
        z = torch.cat([X.real, X.imag], dim=1)
        w = torch.sigmoid(self.gate(z) + self.temb(e)[:, :, None, None])
        re, im = (z * w).chunk(2, dim=1)
        y = torch.fft.irfft2(torch.complex(re, im), s=(H, W), norm="ortho")
        return x + y + self.dw(x)


class THFNLite(nn.Module):
    """variant 'A' = plain U-Net, 'B' = + FreqSkip, 'C' = + FreqSkip + FFT gate."""

    def __init__(self, variant="C", ch=(32, 64, 128)):
        super().__init__()
        self.variant = variant
        fs, fg = variant in ("B", "C"), variant == "C"
        c1, c2, c3 = ch
        self.tmlp = nn.Sequential(nn.Linear(TDIM, TDIM), nn.GELU(), nn.Linear(TDIM, TDIM))
        self.e1, self.e2, self.e3 = Block(1, c1), Block(c1, c2), Block(c2, c3)
        self.mid = Block(c3, c3)
        self.g = nn.ModuleList([FFTGate(c) for c in (c1, c2, c3, c3)]) if fg else None
        self.s = nn.ModuleList([FreqSkip(c) for c in (c1, c2, c3)]) if fs else None
        self.d3, self.d2, self.d1 = Block(c3 + c3, c3), Block(c3 + c2, c2), Block(c2 + c1, c1)
        self.out = nn.Conv2d(c1, 1, 1)

    def _gate(self, i, x, e):
        return self.g[i](x, e) if self.g is not None else x

    def _skip(self, i, x, e):
        return self.s[i](x, e) if self.s is not None else x

    def forward(self, x, t=None):
        if t is None:
            t = torch.ones(x.shape[0], dtype=torch.long, device=x.device)
        e = self.tmlp(t_embed(t))
        h1 = self._gate(0, self.e1(x, e), e)
        h2 = self._gate(1, self.e2(F.avg_pool2d(h1, 2), e), e)
        h3 = self._gate(2, self.e3(F.avg_pool2d(h2, 2), e), e)
        m = self._gate(3, self.mid(F.avg_pool2d(h3, 2), e), e)
        up = lambda a, ref: F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d3(torch.cat([up(m, h3), self._skip(2, h3, e)], 1), e)
        y = self.d2(torch.cat([up(y, h2), self._skip(1, h2, e)], 1), e)
        y = self.d1(torch.cat([up(y, h1), self._skip(0, h1, e)], 1), e)
        return x + self.out(y)


def n_params(net):
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def infer_full(net, img, device):
    """Reflect-pad a full B-scan to a multiple of 8, denoise, crop back, clip to [0,1]."""
    import numpy as np
    H, W = img.shape
    ph, pw = (-H) % 8, (-W) % 8
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None].to(device)
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    y = net(x)[..., :H, :W]
    return y.clamp(0, 1)[0, 0].cpu().numpy()


def self_test(device):
    x = torch.rand(2, 16, 37, 50, device=device)
    X = torch.fft.rfft2(x, norm="ortho")
    assert torch.allclose(torch.fft.irfft2(X, s=x.shape[-2:], norm="ortho"), x, atol=1e-5), "FFT round-trip"
    for v in "ABC":
        net = THFNLite(v).to(device)
        y = net(torch.rand(2, 1, 64, 72, device=device))
        assert y.shape == (2, 1, 64, 72), f"shape {v}"
    return True
