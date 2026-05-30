# =============================================================================
# src/utils/metrics.py
# Métricas de calidad de imagen: PSNR, SSIM y MSE.
# Todas operan sobre tensores float32 en rango [0, 255].
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class PSNR(nn.Module):
    """Peak Signal-to-Noise Ratio. Mayor es mejor."""

    def forward(self, im1, im2, data_range=None):
        if data_range is None:
            data_range = 255 if im1.max() > 1 else 1
        if im1.ndim < 4:
            im1, im2 = im1.unsqueeze(0), im2.unsqueeze(0)
        mse = ((im1 - im2) ** 2).mean(dim=list(range(1, im1.ndim)))
        return 10 * (data_range ** 2 / mse).log10().mean()


class SSIM(nn.Module):
    """Structural Similarity Index. Mayor es mejor."""

    def __init__(self, device='cpu'):
        super().__init__()
        self._device = device
        sigma = 1.5
        truncate = 3.5
        r = int(truncate * sigma + 0.5)
        win_size = 2 * r + 1
        coords = torch.arange(win_size, dtype=torch.float32) - win_size // 2
        g1d = torch.exp(-coords ** 2 / (2 * sigma ** 2))
        g1d /= g1d.sum()
        weight = (g1d.unsqueeze(1) @ g1d.unsqueeze(0)).view(1, 1, win_size, win_size).repeat(3, 1, 1, 1)
        self.register_buffer('weight', weight)

    def forward(self, im1, im2, data_range=None):
        im1 = im1.float().to(self._device)
        im2 = im2.float().to(self._device)
        if im1.ndim < 4:
            im1, im2 = im1.unsqueeze(0), im2.unsqueeze(0)
        if data_range is None:
            data_range = 255 if im1.max() > 1 else 1
        nch = im1.shape[1]
        w = self.weight

        def filt(x):
            return F.conv2d(x, w, groups=nch)

        ux  = filt(im1);  uy  = filt(im2)
        vx  = filt(im1 * im1) - ux * ux
        vy  = filt(im2 * im2) - uy * uy
        vxy = filt(im1 * im2) - ux * uy
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        S = (2 * ux * uy + C1) * (2 * vxy + C2) / ((ux ** 2 + uy ** 2 + C1) * (vx + vy + C2))
        return S.mean()


class MSE(nn.Module):
    """Mean Squared Error. Menor es mejor."""

    def forward(self, im1, im2):
        return F.mse_loss(im1.float(), im2.float())


def build_metrics(device):
    """Instancia y devuelve (psnr_fn, ssim_fn, mse_fn) en el dispositivo dado."""
    psnr_fn = PSNR().to(device)
    ssim_fn = SSIM(device=device).to(device)
    mse_fn  = MSE().to(device)
    return psnr_fn, ssim_fn, mse_fn
