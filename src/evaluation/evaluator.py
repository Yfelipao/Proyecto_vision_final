# =============================================================================
# src/evaluation/evaluator.py
# Lógica de evaluación cuantitativa para:
#   · Modelos CNN (MSResNet base y fine-tuned)
#   · Filtro de Wiener
# =============================================================================

import numpy as np
import torch
from tqdm import tqdm


def evaluate(model, loader, device, psnr_fn, ssim_fn, mse_fn,
             max_batches=None, desc='Evaluando'):
    """Evalúa un modelo MSResNet sobre un DataLoader.

    Compatible con REDSDataset y REDSSharpBlurredDataset.
    Usa output_pyramid[0], que corresponde a la resolución completa.

    Returns:
        dict con claves 'PSNR', 'SSIM', 'MSE'.
    """
    model.eval()
    total_psnr = total_ssim = total_mse = 0.0
    count = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, ncols=90)
        for i, batch in enumerate(pbar):
            if max_batches and i >= max_batches:
                break
            blur_pyr, sharp_pyr = batch[0], batch[1]
            blur_dev  = [b.to(device, dtype=torch.float32) for b in blur_pyr]
            sharp_dev = [s.to(device, dtype=torch.float32) for s in sharp_pyr]

            output_pyr = model(blur_dev)
            # [0] = resolución completa (mayor a menor en la pirámide)
            pred   = output_pyr[0].clamp(0, 255).round()
            target = sharp_dev[0]

            total_psnr += psnr_fn(pred, target).item()
            total_ssim += ssim_fn(pred, target).item()
            total_mse  += mse_fn(pred, target).item()
            count += 1
            pbar.set_postfix(PSNR=f'{total_psnr / count:.2f}',
                             SSIM=f'{total_ssim / count:.4f}')

    return {
        'PSNR': total_psnr / count,
        'SSIM': total_ssim / count,
        'MSE' : total_mse  / count,
    }


def wiener_filter_image(img_np, psf_size=25, noise_var=0.01):
    """Aplica el filtro de Wiener en dominio frecuencial con PSF de movimiento horizontal.

    Args:
        img_np:    HxWxC, float32 o uint8, rango [0, 255].
        psf_size:  longitud del kernel de movimiento asumido.
        noise_var: parámetro de regularización (relación señal/ruido inversa).

    Returns:
        float32 HxWxC en [0, 255].
    """
    psf = np.zeros((psf_size, psf_size), dtype=np.float32)
    psf[psf_size // 2, :] = 1.0 / psf_size

    img_01    = img_np.astype(np.float32) / 255.0
    restored  = np.zeros_like(img_01)

    for c in range(3):
        H  = np.fft.fft2(psf, s=img_01.shape[:2])
        H2 = np.abs(H) ** 2
        W  = np.conj(H) / (H2 + noise_var)
        restored[..., c] = np.real(np.fft.ifft2(W * np.fft.fft2(img_01[..., c])))

    return np.clip(restored, 0, 1) * 255.0


def evaluate_wiener(loader, device, psnr_fn, ssim_fn, mse_fn,
                    psf_size=25, noise_var=0.01, max_batches=None):
    """Evalúa el filtro de Wiener sobre un DataLoader.

    Compatible con REDSDataset y REDSSharpBlurredDataset.
    Opera directamente sobre las imágenes a resolución completa (índice [0]).

    Returns:
        dict con claves 'PSNR', 'SSIM', 'MSE'.
    """
    total_psnr = total_ssim = total_mse = 0.0
    count = 0

    pbar = tqdm(loader, desc='Wiener', ncols=90)
    for i, batch in enumerate(pbar):
        if max_batches and i >= max_batches:
            break
        blur_pyr, sharp_pyr = batch[0], batch[1]
        blur_batch  = blur_pyr[0]   # (B, C, H, W) — resolución completa
        sharp_batch = sharp_pyr[0]

        for b_idx in range(blur_batch.shape[0]):
            blur_np  = blur_batch[b_idx].permute(1, 2, 0).numpy().astype(np.float32)
            sharp_np = sharp_batch[b_idx].permute(1, 2, 0).numpy().astype(np.float32)
            wien_np  = wiener_filter_image(blur_np, psf_size, noise_var)

            p = torch.from_numpy(wien_np.transpose(2, 0, 1)).float().unsqueeze(0)
            s = torch.from_numpy(sharp_np.transpose(2, 0, 1)).float().unsqueeze(0)

            total_psnr += psnr_fn(p, s).item()
            total_ssim += ssim_fn(p.to(device), s.to(device)).item()
            total_mse  += mse_fn(p, s).item()
            count += 1

        pbar.set_postfix(PSNR=f'{total_psnr / count:.2f}',
                         SSIM=f'{total_ssim / count:.4f}')

    return {
        'PSNR': total_psnr / count,
        'SSIM': total_ssim / count,
        'MSE' : total_mse  / count,
    }


def print_table(results, title=''):
    """Imprime una tabla comparativa de resultados."""
    if title:
        print(f'\n{title}')
    print(f'\n{"Método":<26} {"PSNR (dB)":>10} {"SSIM":>8} {"MSE":>12}')
    print('─' * 60)
    for name, r in results:
        print(f'{name:<26} {r["PSNR"]:>10.4f} {r["SSIM"]:>8.4f} {r["MSE"]:>12.4f}')


def print_summary_table(results_real, results_synth):
    """Imprime tabla resumen con los dos escenarios lado a lado."""
    print('=' * 75)
    print(f'{"": <26} {"── Escenario 1 (real) ──":^25}  {"── Escenario 2 (sint.) ──":^25}')
    print(f'{"Método":<26} {"PSNR":>8} {"SSIM":>8} {"MSE":>8}  {"PSNR":>8} {"SSIM":>8} {"MSE":>8}')
    print('─' * 75)
    for (name, r1), (_, r2) in zip(results_real, results_synth):
        print(f'{name:<26} {r1["PSNR"]:>8.2f} {r1["SSIM"]:>8.4f} {r1["MSE"]:>8.2f}  '
              f'{r2["PSNR"]:>8.2f} {r2["SSIM"]:>8.4f} {r2["MSE"]:>8.2f}')
    print('=' * 75)
