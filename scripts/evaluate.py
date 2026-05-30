#!/usr/bin/env python3
# =============================================================================
# scripts/evaluate.py
# Evalúa los tres métodos (modelo base, fine-tuned y filtro de Wiener)
# en los dos escenarios de evaluación y genera visualizaciones cualitativas.
#
# Uso:
#   python scripts/evaluate.py
#   python scripts/evaluate.py --max-batches 20   # evaluación rápida
#   python scripts/evaluate.py --no-viz           # solo métricas, sin figuras
# =============================================================================

import argparse
import sys
from pathlib import Path

# Permite importar desde la raíz del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from configs.config import (
    DEVICE, REDS_ROOT,
    BASE_MODEL_PATH, FINETUNED_MODEL_PATH,
    MODEL_ARGS, BATCH_SIZE, NUM_WORKERS,
    SYNTH_KERNEL_SIZE, SYNTH_ANGLE,
    WIENER_PSF_SIZE, WIENER_NOISE_VAR,
    SAMPLE_IDXS, RESULTS_DIR,
)
from src.models    import MSResNet, load_pretrained
from src.datasets  import REDSDataset, REDSSharpBlurredDataset
from src.utils     import build_metrics
from src.evaluation import (
    evaluate, evaluate_wiener,
    print_table, print_summary_table,
    compare_all_methods,
)


def build_loaders(n_scales):
    val_dataset = REDSDataset(REDS_ROOT, mode='val', n_scales=n_scales)
    val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    synth_dataset = REDSSharpBlurredDataset(
        REDS_ROOT, n_scales=n_scales,
        kernel_size=SYNTH_KERNEL_SIZE, angle=SYNTH_ANGLE
    )
    synth_loader = DataLoader(synth_dataset, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    return val_dataset, val_loader, synth_dataset, synth_loader


def main(args):
    print(f'\nDispositivo : {DEVICE}')
    if DEVICE.type == 'cuda':
        print(f'GPU         : {torch.cuda.get_device_name(0)}')

    # ── Modelos ───────────────────────────────────────────────────────────────
    print('\n=== Cargando modelos ===')
    model_base = MSResNet(MODEL_ARGS).to(DEVICE)
    model_base = load_pretrained(model_base, BASE_MODEL_PATH, DEVICE)
    model_base.eval()

    model_ft = MSResNet(MODEL_ARGS).to(DEVICE)
    model_ft = load_pretrained(model_ft, FINETUNED_MODEL_PATH, DEVICE)
    model_ft.eval()

    # ── Datasets ──────────────────────────────────────────────────────────────
    print('\n=== Preparando datasets ===')
    val_dataset, val_loader, synth_dataset, synth_loader = build_loaders(
        MODEL_ARGS['n_scales']
    )

    # ── Métricas ──────────────────────────────────────────────────────────────
    psnr_fn, ssim_fn, mse_fn = build_metrics(DEVICE)
    mb = args.max_batches or None

    # ── Escenario 1: desenfoque real ──────────────────────────────────────────
    print('\n' + '=' * 60)
    print('ESCENARIO 1 — Desenfoque real (REDS val)')
    print('=' * 60)

    res_base_real = evaluate(model_base, val_loader, DEVICE,
                             psnr_fn, ssim_fn, mse_fn,
                             max_batches=mb, desc='Base  | real')

    res_ft_real = evaluate(model_ft, val_loader, DEVICE,
                           psnr_fn, ssim_fn, mse_fn,
                           max_batches=mb, desc='FT    | real')

    res_wiener_real = evaluate_wiener(val_loader, DEVICE,
                                      psnr_fn, ssim_fn, mse_fn,
                                      psf_size=WIENER_PSF_SIZE,
                                      noise_var=WIENER_NOISE_VAR,
                                      max_batches=mb)

    results_real = [
        ('Wiener (kernel estimado)', res_wiener_real),
        ('Modelo base (GOPRO)',       res_base_real),
        ('Modelo fine-tuned (REDS)',  res_ft_real),
    ]
    print_table(results_real, title='Tabla — Escenario 1')

    # ── Escenario 2: desenfoque sintético ─────────────────────────────────────
    print('\n' + '=' * 60)
    print('ESCENARIO 2 — Desenfoque sintético sobre imágenes sharp')
    print('=' * 60)

    res_base_synth = evaluate(model_base, synth_loader, DEVICE,
                              psnr_fn, ssim_fn, mse_fn,
                              max_batches=mb, desc='Base  | synth')

    res_ft_synth = evaluate(model_ft, synth_loader, DEVICE,
                            psnr_fn, ssim_fn, mse_fn,
                            max_batches=mb, desc='FT    | synth')

    res_wiener_synth = evaluate_wiener(synth_loader, DEVICE,
                                       psnr_fn, ssim_fn, mse_fn,
                                       psf_size=SYNTH_KERNEL_SIZE,
                                       noise_var=WIENER_NOISE_VAR,
                                       max_batches=mb)

    results_synth = [
        ('Wiener (kernel conocido)',  res_wiener_synth),
        ('Modelo base (GOPRO)',        res_base_synth),
        ('Modelo fine-tuned (REDS)',   res_ft_synth),
    ]
    print_table(results_synth, title='Tabla — Escenario 2')

    # ── Resumen global ────────────────────────────────────────────────────────
    print('\n')
    print_summary_table(results_real, results_synth)

    # ── Visualización cualitativa ─────────────────────────────────────────────
    if not args.no_viz:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        print('\n=== Visualización cualitativa ===')

        for idx in SAMPLE_IDXS:
            print(f'\n── Escenario 1 · Índice {idx} ──')
            save = RESULTS_DIR / f'escenario1_idx{idx}.png' if args.save_figs else None
            compare_all_methods(
                model_base, model_ft, val_dataset,
                psnr_fn, ssim_fn,
                idx=idx, device=DEVICE,
                psf_size=WIENER_PSF_SIZE, noise_var=WIENER_NOISE_VAR,
                save_path=save,
            )

        for idx in SAMPLE_IDXS:
            print(f'\n── Escenario 2 · Índice {idx} ──')
            save = RESULTS_DIR / f'escenario2_idx{idx}.png' if args.save_figs else None
            compare_all_methods(
                model_base, model_ft, synth_dataset,
                psnr_fn, ssim_fn,
                idx=idx, device=DEVICE,
                psf_size=SYNTH_KERNEL_SIZE, noise_var=WIENER_NOISE_VAR,
                save_path=save,
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluación de métodos de deblurring')
    parser.add_argument('--max-batches', type=int, default=None,
                        help='Limitar número de batches (útil para pruebas rápidas)')
    parser.add_argument('--no-viz',    action='store_true',
                        help='Omitir visualización cualitativa')
    parser.add_argument('--save-figs', action='store_true',
                        help='Guardar figuras en results/')
    main(parser.parse_args())
