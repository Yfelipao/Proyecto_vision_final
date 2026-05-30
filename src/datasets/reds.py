# =============================================================================
# src/datasets/reds.py
# Datasets para el conjunto de validación REDS.
#   · REDSDataset            — pares (blur_real, sharp)
#   · REDSSharpBlurredDataset — pares (blur_sintético, sharp)
# =============================================================================

import random
from pathlib import Path

import numpy as np
import imageio.v2 as imageio
import scipy.ndimage as ndi
import torch
from torch.utils.data import Dataset
from skimage.transform import pyramid_gaussian
from skimage.color import rgb2hsv, hsv2rgb


# ── Utilidades de pirámide ────────────────────────────────────────────────────

def generate_gaussian_pyramid(img_np, n_scales=3):
    """img_np: HxWxC float32 en [0,255]. Devuelve lista de tensores CxHxW,
    ordenada de mayor a menor resolución (índice 0 = resolución completa).
    """
    pyramid = list(pyramid_gaussian(img_np, max_layer=n_scales - 1,
                                    channel_axis=-1))
    tensors = []
    for level in pyramid:
        level = np.clip(level, 0.0, 255.0).astype(np.float32)
        t = torch.from_numpy(np.ascontiguousarray(level.transpose(2, 0, 1)))
        tensors.append(t)
    return tensors


# ── Desenfoque sintético ──────────────────────────────────────────────────────

def apply_motion_blur(img_np, kernel_size=25, angle=0.0):
    """Aplica desenfoque de movimiento lineal.

    Args:
        img_np:      HxWxC, float32, rango [0, 255].
        kernel_size: longitud del kernel de barra.
        angle:       ángulo en grados (0 = horizontal).

    Returns:
        float32 HxWxC en [0, 255].
    """
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size

    if angle != 0:
        kernel = ndi.rotate(kernel, angle, reshape=False)
        kernel = np.clip(kernel, 0, None)
        s = kernel.sum()
        if s > 0:
            kernel /= s

    img_01 = img_np / 255.0
    blurred = np.stack(
        [ndi.convolve(img_01[..., c], kernel, mode='reflect') for c in range(3)],
        axis=-1
    )
    return np.clip(blurred, 0, 1) * 255.0


# ── Datasets ──────────────────────────────────────────────────────────────────

class REDSDataset(Dataset):
    """Pares (blur_real, sharp) del conjunto REDS.

    Estructura esperada en root:
        root/<mode>/<mode>_blur/<clip>/<frame>.png
        root/<mode>/<mode>_sharp/<clip>/<frame>.png
    """

    def __init__(self, root, mode='val', n_scales=3,
                 patch_size=256, augment=True):
        super().__init__()
        self.mode       = mode
        self.n_scales   = n_scales
        self.patch_size = patch_size
        self.augment    = augment

        blur_folder  = f'{mode}_blur'
        sharp_folder = f'{mode}_sharp'
        self.blur_dir  = Path(root) / mode / blur_folder
        self.sharp_dir = Path(root) / mode / sharp_folder

        blur_rel  = sorted(p.relative_to(self.blur_dir)  for p in self.blur_dir.rglob('*.png'))
        sharp_rel = sorted(p.relative_to(self.sharp_dir) for p in self.sharp_dir.rglob('*.png'))
        common = sorted(set(blur_rel) & set(sharp_rel))

        if not common:
            raise RuntimeError(f'No se encontraron pares en {self.blur_dir}')

        self.blur_paths  = [self.blur_dir  / p for p in common]
        self.sharp_paths = [self.sharp_dir / p for p in common]

        print(f'REDSDataset [{mode}]: {len(common)} pares encontrados.')

    def __len__(self):
        return len(self.blur_paths)

    def _read(self, path):
        img = imageio.imread(str(path))
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        if img.dtype == np.uint16:
            img = img / 65535.0 * 255.0
        return img.astype(np.float32)

    def _crop(self, blur, sharp, ps):
        h, w, _ = blur.shape
        py = random.randrange(0, h - ps + 1)
        px = random.randrange(0, w - ps + 1)
        return blur[py:py + ps, px:px + ps], sharp[py:py + ps, px:px + ps]

    def _augment(self, blur, sharp):
        if random.random() > 0.5:
            blur, sharp = blur[:, ::-1], sharp[:, ::-1]
        if random.random() > 0.5:
            blur, sharp = blur[::-1], sharp[::-1]
        if random.random() > 0.5:
            blur, sharp = blur.transpose(1, 0, 2), sharp.transpose(1, 0, 2)
        order = list(range(3))
        random.shuffle(order)
        blur, sharp = blur[..., order], sharp[..., order]
        factor = np.random.uniform(0.5, 1.5)
        for img in [blur, sharp]:
            hsv = rgb2hsv(img / 255.0)
            hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 1)
            img[:] = (hsv2rgb(hsv) * 255.0).clip(0, 255)
        return blur.astype(np.float32), sharp.astype(np.float32)

    def __getitem__(self, idx):
        blur  = self._read(self.blur_paths[idx])
        sharp = self._read(self.sharp_paths[idx])

        if self.mode == 'train':
            blur, sharp = self._crop(blur, sharp, self.patch_size)
            if self.augment:
                blur, sharp = self._augment(blur, sharp)

        blur_pyr  = generate_gaussian_pyramid(blur,  self.n_scales)
        sharp_pyr = generate_gaussian_pyramid(sharp, self.n_scales)
        rel = str(self.blur_paths[idx].relative_to(self.blur_dir))
        return blur_pyr, sharp_pyr, idx, rel


class REDSSharpBlurredDataset(Dataset):
    """Toma las imágenes sharp de REDS val y les aplica desenfoque sintético al vuelo.

    Útil para el Escenario 2: el filtro de Wiener conoce exactamente el kernel usado.
    """

    def __init__(self, root, n_scales=3, kernel_size=25, angle=0.0):
        super().__init__()
        self.n_scales    = n_scales
        self.kernel_size = kernel_size
        self.angle       = angle

        sharp_dir = Path(root) / 'val' / 'val_sharp'
        self.sharp_paths = sorted(sharp_dir.rglob('*.png'))
        self.sharp_dir   = sharp_dir

        if not self.sharp_paths:
            raise RuntimeError(f'No se encontraron imágenes en {sharp_dir}')

        print(f'REDSSharpBlurredDataset: {len(self.sharp_paths)} imágenes.')
        print(f'  Kernel: tamaño={kernel_size}, ángulo={angle}°')

    def __len__(self):
        return len(self.sharp_paths)

    def _read(self, path):
        img = imageio.imread(str(path))
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        if img.dtype == np.uint16:
            img = img / 65535.0 * 255.0
        return img.astype(np.float32)

    def __getitem__(self, idx):
        sharp   = self._read(self.sharp_paths[idx])
        blurred = apply_motion_blur(sharp, self.kernel_size, self.angle)

        blur_pyr  = generate_gaussian_pyramid(blurred, self.n_scales)
        sharp_pyr = generate_gaussian_pyramid(sharp,   self.n_scales)
        rel = str(self.sharp_paths[idx].relative_to(self.sharp_dir))
        return blur_pyr, sharp_pyr, idx, rel
