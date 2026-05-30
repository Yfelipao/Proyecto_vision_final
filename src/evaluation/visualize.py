# =============================================================================
# src/evaluation/visualize.py
# Visualización cualitativa: compara los tres métodos para ejemplos del dataset.
# =============================================================================

import numpy as np
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import torch

from src.evaluation.evaluator import wiener_filter_image
from src.datasets.reds import apply_motion_blur


def compare_all_methods(
    model_base, model_ft, dataset, psnr_fn, ssim_fn,
    idx=0, device='cpu', psf_size=25, noise_var=0.01,
    save_path=None, crop_region=None
):
    """Genera una figura con cinco paneles comparando los tres métodos.

    Paneles: Entrada (blur) | Wiener | Modelo base | Modelo fine-tuned | Referencia (sharp)
    Cada panel incluye PSNR y SSIM individuales.

    Compatible con REDSDataset y REDSSharpBlurredDataset.

    Args:
        model_base:  MSResNet pre-entrenado en GOPRO.
        model_ft:    MSResNet con fine-tuning en REDS.
        dataset:     instancia de REDSDataset o REDSSharpBlurredDataset.
        psnr_fn:     instancia de PSNR.
        ssim_fn:     instancia de SSIM.
        idx:         índice de la imagen en el dataset.
        device:      torch.device.
        psf_size:    tamaño del PSF para el filtro de Wiener.
        noise_var:   regularización del filtro de Wiener.
        save_path:   si se indica, guarda la figura en esa ruta.
        crop_region: tupla (y0, x0, height, width) para recortar antes de mostrar.
    """
    model_base.eval()
    model_ft.eval()

    # ── Cargar muestra y correr modelos ───────────────────────────────────────
    sample = dataset[idx]
    blur_pyr, sharp_pyr, _, name = sample[0], sample[1], sample[2], sample[3]

    blur_dev = [b.unsqueeze(0).to(device, dtype=torch.float32) for b in blur_pyr]

    with torch.no_grad():
        blur_base = [b.clone() for b in blur_dev]
        blur_ft   = [b.clone() for b in blur_dev]
        out_base  = model_base(blur_base)
        out_ft    = model_ft(blur_ft)

    def to_np(t):
        if t.ndim == 4:
            t = t.squeeze(0)
        return t.clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy()

    # ── Imágenes a resolución completa desde disco ────────────────────────────
    if hasattr(dataset, 'blur_paths'):          # REDSDataset — blur real
        blur_raw = np.array(imageio.imread(str(dataset.blur_paths[idx])))
        sharp_np = np.array(imageio.imread(str(dataset.sharp_paths[idx])))
    else:                                        # REDSSharpBlurredDataset
        sharp_np = np.array(imageio.imread(str(dataset.sharp_paths[idx])))
        blur_raw = apply_motion_blur(
            sharp_np.astype(np.float32), dataset.kernel_size, dataset.angle
        ).astype(np.uint8)

    wien_np  = wiener_filter_image(blur_raw, psf_size, noise_var).astype(np.uint8)
    base_np  = to_np(out_base[0])   # [0] = resolución completa
    ft_np    = to_np(out_ft[0])

    # ── Recorte opcional ──────────────────────────────────────────────────────
    if crop_region:
        y0, x0, ch, cw = crop_region
        slc = np.s_[y0:y0 + ch, x0:x0 + cw]
        blur_raw, wien_np, base_np, ft_np, sharp_np = (
            a[slc] for a in [blur_raw, wien_np, base_np, ft_np, sharp_np]
        )

    # ── Métricas individuales ─────────────────────────────────────────────────
    def metrics(pred_np, ref_np):
        p = torch.from_numpy(pred_np.astype(np.float32).transpose(2, 0, 1)).unsqueeze(0)
        s = torch.from_numpy(ref_np.astype(np.float32).transpose(2, 0, 1)).unsqueeze(0)
        return psnr_fn(p, s).item(), ssim_fn(p.to(device), s.to(device)).item()

    wp, ws = metrics(wien_np, sharp_np)
    bp, bs = metrics(base_np, sharp_np)
    fp, fs = metrics(ft_np,   sharp_np)

    # ── Figura ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(30, 6))
    panels = [
        (blur_raw, 'Entrada (blur)'),
        (wien_np,  f'Filtro de Wiener\nPSNR={wp:.2f} dB  SSIM={ws:.4f}'),
        (base_np,  f'Modelo base\nPSNR={bp:.2f} dB  SSIM={bs:.4f}'),
        (ft_np,    f'Modelo fine-tuned\nPSNR={fp:.2f} dB  SSIM={fs:.4f}'),
        (sharp_np, 'Referencia (sharp)'),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img.astype(np.uint8))
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    plt.suptitle(f'Ejemplo: {name}', fontsize=12, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f'  Figura guardada en: {save_path}')

    plt.show()
    print(f'  Wiener       PSNR={wp:.2f} dB  SSIM={ws:.4f}')
    print(f'  Modelo base  PSNR={bp:.2f} dB  SSIM={bs:.4f}')
    print(f'  Fine-tuned   PSNR={fp:.2f} dB  SSIM={fs:.4f}')
