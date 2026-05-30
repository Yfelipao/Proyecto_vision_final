# =============================================================================
# configs/config.py
# Configuración central del proyecto. Ajusta las rutas y parámetros aquí.
# =============================================================================

import torch
from pathlib import Path

# ── Dispositivo ───────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Rutas ─────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / 'results'

# Raíz del dataset REDS descomprimido.
# Estructura esperada:
#   REDS_ROOT/val/val_blur/   <subfolder>/<frame>.png
#   REDS_ROOT/val/val_sharp/  <subfolder>/<frame>.png
REDS_ROOT = Path('/content/REDS')

# Pesos de los modelos
BASE_MODEL_PATH      = Path('/content/model-1000.pt')
FINETUNED_MODEL_PATH = Path('/content/model-100.pt')

# ── Arquitectura MSResNet ─────────────────────────────────────────────────────
MODEL_ARGS = {
    'n_resblocks': 19,
    'n_feats'    : 64,
    'kernel_size': 5,
    'n_scales'   : 3,
    'rgb_range'  : 255,
}

# ── Dataset ───────────────────────────────────────────────────────────────────
BATCH_SIZE  = 4
NUM_WORKERS = 4

# ── Escenario 2: desenfoque sintético ─────────────────────────────────────────
SYNTH_KERNEL_SIZE = 25    # tamaño del kernel de movimiento
SYNTH_ANGLE       = 0     # ángulo en grados (0 = horizontal)

# ── Filtro de Wiener ──────────────────────────────────────────────────────────
WIENER_PSF_SIZE  = 25
WIENER_NOISE_VAR = 0.01

# ── Visualización ─────────────────────────────────────────────────────────────
SAMPLE_IDXS = [0, 8, 50]   # índices de imágenes para visualización cualitativa
