#!/usr/bin/env python3
# =============================================================================
# scripts/finetune.py
# Prepara el entorno y lanza el fine-tuning del modelo base GOPRO sobre REDS,
# usando el repositorio oficial DeepDeblur-PyTorch.
#
# Uso:
#   python scripts/finetune.py [--base-model PATH] [--end-epoch N]
#
# Pasos:
#   1. Instala dependencias y gdown
#   2. Descarga datos de entrenamiento, validación y modelo base
#   3. Clona DeepDeblur-PyTorch y estructura los datos
#   4. Aplica parches de compatibilidad
#   5. Lanza main.py con los hiperparámetros de fine-tuning
# =============================================================================

import argparse
import os
import subprocess
from pathlib import Path


# ── IDs de Google Drive ───────────────────────────────────────────────────────
GDRIVE_TRAIN     = '19H3HF-UA8-XcwlDgvCiIbwVVN9OmeJR9'
GDRIVE_VAL       = '1-R9tLN_rKmOlXAdhdXO62N2Xku8XzQbw'
GDRIVE_BASE_MODEL= '1SoSKO1WzZyFBBS6pWHxtCtmESStvICcJ'

REPO_URL  = 'https://github.com/SeungjunNah/DeepDeblur-PyTorch.git'
REPO_DIR  = Path('/content/DeepDeblur-PyTorch')
DATA_ROOT = REPO_DIR / 'src' / 'data' / 'REDS'


def run(cmd, cwd=None):
    print(f'  $ {cmd}')
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def download(fid, dest):
    dest = Path(dest)
    if dest.exists():
        print(f'  Ya existe: {dest}')
        return
    run(f'gdown {fid} -O {dest}')


def main(args):
    # ── 1. Dependencias ───────────────────────────────────────────────────────
    print('\n=== 1/5 · Instalando dependencias ===')
    run('pip install gdown imageio scikit-image tqdm -q')

    # ── 2. Descargar datos y modelo base ──────────────────────────────────────
    print('\n=== 2/5 · Descargando datos y modelo base ===')
    download(GDRIVE_TRAIN,      '/content/train_2.zip')
    download(GDRIVE_VAL,        '/content/val.zip')
    download(GDRIVE_BASE_MODEL, '/content/model-1000.pt')

    # ── 3. Clonar repositorio y estructurar datos ─────────────────────────────
    print('\n=== 3/5 · Clonando DeepDeblur-PyTorch ===')
    if not REPO_DIR.exists():
        run(f'git clone {REPO_URL} {REPO_DIR}')
    else:
        print(f'  Ya existe: {REPO_DIR}')

    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    if not (DATA_ROOT / 'train').exists():
        run(f'unzip -q /content/train_2.zip -d {DATA_ROOT}')
    if not (DATA_ROOT / 'val').exists():
        run(f'unzip -q /content/val.zip     -d {DATA_ROOT}')

    # Colocar modelo base donde lo espera el script
    model_dir = REPO_DIR / 'experiment' / 'GOPRO_L1_amp' / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_dest = model_dir / 'model_best.pt'
    if not model_dest.exists():
        run(f'cp /content/model-1000.pt {model_dest}')

    (REPO_DIR / 'experiment' / 'GOPRO_REDS_finetune').mkdir(parents=True, exist_ok=True)

    # Verificar estructura
    print('\n  Estructura REDS:')
    run(f'ls {DATA_ROOT}/train')
    run(f'ls {DATA_ROOT}/val')

    # ── 4. Parches de compatibilidad ──────────────────────────────────────────
    print('\n=== 4/5 · Aplicando parches de compatibilidad ===')

    # Parche 1: multichannel → channel_axis (scikit-image >= 0.19)
    run(r"sed -i 's/multichannel=True/channel_axis=-1/g' "
        f"{REPO_DIR}/src/data/common.py")
    print('  Parche 1 aplicado: multichannel → channel_axis')

    # Parche 2: weights_only=False (PyTorch >= 2.0)
    run(r"sed -i 's/args_old = torch.load(argname)/"
        r"args_old = torch.load(argname, weights_only=False)/g' "
        f"{REPO_DIR}/src/option.py")
    print('  Parche 2 aplicado: weights_only=False en option.py')

    # ── 5. Fine-tuning ────────────────────────────────────────────────────────
    print('\n=== 5/5 · Lanzando fine-tuning ===')
    src_dir = REPO_DIR / 'src'
    run(
        f'python main.py '
        f'--model MSResNet '
        f'--pretrained {model_dest} '
        f'--save_dir GOPRO_REDS_finetune '
        f'--dataset REDS '
        f'--data_train REDS '
        f'--data_val REDS '
        f'--data_test REDS '
        f'--data_root {REPO_DIR}/src/data/ '
        f'--num_workers 4 '
        f'--start_epoch 0 '
        f'--end_epoch {args.end_epoch} '
        f'--lr {args.lr} '
        f'--batch_size {args.batch_size} '
        f'--amp True '
        f'--patch_size {args.patch_size} '
        f'--test_every 1000',
        cwd=src_dir
    )

    print('\n✓ Fine-tuning completado.')
    print(f'  Pesos guardados en: {REPO_DIR}/experiment/GOPRO_REDS_finetune/')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tuning MSResNet sobre REDS')
    parser.add_argument('--end-epoch',  type=int,   default=100,  help='Épocas de entrenamiento')
    parser.add_argument('--lr',         type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--batch-size', type=int,   default=12,   help='Batch size')
    parser.add_argument('--patch-size', type=int,   default=384,  help='Patch size')
    main(parser.parse_args())
