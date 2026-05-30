#!/usr/bin/env python3
# =============================================================================
# scripts/setup.py
# Descarga los modelos y el conjunto de validación REDS desde Google Drive
# y los coloca en las rutas esperadas por config.py.
#
# Uso:
#   python scripts/setup.py
# =============================================================================

import os
import subprocess
import sys
from pathlib import Path

# ── IDs de Google Drive ───────────────────────────────────────────────────────
FILES = {
    'model-1000.pt': '1SoSKO1WzZyFBBS6pWHxtCtmESStvICcJ',   # modelo base
    'model-100.pt' : '1xIpljPUxaf4hpwgGJ55si4akbpkNo533',   # modelo fine-tuned
    'val.zip'      : '1-R9tLN_rKmOlXAdhdXO62N2Xku8XzQbw',   # dataset REDS val
}

REDS_ROOT   = Path('/content/REDS')
MODELS_DIR  = Path('/content')


def run(cmd):
    print(f'  $ {cmd}')
    subprocess.run(cmd, shell=True, check=True)


def download(file_id, dest):
    if Path(dest).exists():
        print(f'  Ya existe: {dest}')
        return
    run(f'gdown {file_id} -O {dest}')


def main():
    print('\n=== 1/3 · Instalando gdown ===')
    run('pip install gdown -q')

    print('\n=== 2/3 · Descargando modelos y dataset ===')
    for name, fid in FILES.items():
        dest = MODELS_DIR / name
        print(f'\n→ {name}')
        download(fid, str(dest))

    print('\n=== 3/3 · Descomprimiendo REDS val ===')
    REDS_ROOT.mkdir(parents=True, exist_ok=True)
    val_zip = MODELS_DIR / 'val.zip'
    if not (REDS_ROOT / 'val').exists():
        run(f'unzip -q {val_zip} -d {REDS_ROOT}')
    else:
        print(f'  Ya descomprimido en {REDS_ROOT}')

    print('\n✓ Setup completado.')
    print(f'  Modelos en  : {MODELS_DIR}')
    print(f'  Dataset en  : {REDS_ROOT}')


if __name__ == '__main__':
    main()
