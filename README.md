# Image Deblurring — Comparación Wiener vs MSResNet con Fine-Tuning (REDS)

Proyecto de la asignatura **Visión por Computadora**.  
Comparación entre el filtro clásico de Wiener y una red CNN multiescala (MSResNet)
con y sin fine-tuning sobre el dataset REDS.

> Nah et al., *Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring*, CVPR 2017.  
> Repositorio oficial: [SeungjunNah/DeepDeblur-PyTorch](https://github.com/SeungjunNah/DeepDeblur-PyTorch)

---

## Estructura del repositorio

```
deblurring-reds/
│
├── configs/
│   └── config.py           # Parámetros y rutas centralizados (editar aquí)
│
├── src/
│   ├── models/
│   │   └── msresnet.py     # Arquitectura MSResNet + función de carga de pesos
│   ├── datasets/
│   │   └── reds.py         # REDSDataset (blur real) y REDSSharpBlurredDataset (sintético)
│   ├── utils/
│   │   └── metrics.py      # PSNR, SSIM, MSE
│   └── evaluation/
│       ├── evaluator.py    # evaluate(), evaluate_wiener(), tablas de resultados
│       └── visualize.py    # compare_all_methods() — figura de 5 paneles
│
├── scripts/
│   ├── setup.py            # Descarga modelos y dataset REDS desde Google Drive
│   ├── finetune.py         # Lanza el fine-tuning completo sobre Colab
│   └── evaluate.py         # Evaluación cuantitativa y visualización cualitativa
│
├── results/                # Figuras generadas (se crea automáticamente)
├── requirements.txt
└── README.md
```

---

## Ejemplo de ejecución (consumo de VRAM de 7-8GB aprox)

### 1 · Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2 · Descargar modelos y dataset

```bash
python scripts/setup.py
```

Descarga desde Google Drive:
- `model-1000.pt` — modelo base pre-entrenado en GOPRO
- `model-100.pt`  — modelo con fine-tuning sobre REDS (100 épocas)
- `val.zip`       — conjunto de validación REDS (~741 MB)

### 3 · Evaluar

```bash
# Evaluación completa con visualizaciones
python scripts/evaluate.py --save-figs

# Evaluación rápida (primeros 20 batches)
python scripts/evaluate.py --max-batches 20

# Solo métricas, sin figuras
python scripts/evaluate.py --no-viz
```

### 4 · Fine-tuning (consumo de VRAM 15-17GB aprox)

```bash
python scripts/finetune.py --end-epoch 100 --lr 1e-5 --batch-size 12
```

---

## Ejecución en Google Colab (probado con GPU A100)

### 1 · Clonar repositorio

```bash
!git clone https://github.com/Yfelipao/Proyecto_vision_final.git
```

### 2 · Instalar dependencias

```bash
!pip install -r /content/Proyecto_vision_final/requirements.txt
```

### 3 · Descargar modelos y dataset

```bash
!python /content/Proyecto_vision_final/scripts/setup.py
```

Descarga desde Google Drive:
- `model-1000.pt` — modelo base pre-entrenado en GOPRO
- `model-100.pt`  — modelo con fine-tuning sobre REDS (100 épocas)
- `val.zip`       — conjunto de validación REDS (~741 MB)

### 4 · Evaluar

```bash
# Evaluación completa con visualizaciones
!python  /content/Proyecto_vision_final/scripts/evaluate.py --save-figs

# Evaluación rápida (primeros 20 batches)
!python /content/Proyecto_vision_final/scripts/evaluate.py --max-batches 20

# Solo métricas, sin figuras
!python /content/Proyecto_vision_final/scripts/evaluate.py --no-viz
```

### 5 · Fine-tuning (entrenado con la gpu A100)

```bash
!python /content/Proyecto_vision_final/scripts/finetune.py --end-epoch 100 --lr 1e-5 --batch-size 12
```

---

## Métodos comparados

| Método | Descripción |
|---|---|
| **Filtro de Wiener** | Método clásico en dominio frecuencial. Asume PSF de movimiento lineal. |
| **Modelo base** | MSResNet pre-entrenado en GOPRO (sin adaptar a REDS). |
| **Modelo fine-tuned** | MSResNet fine-tuned sobre REDS con lr=1e-5, 100 épocas. |

---

## Escenarios de evaluación

**Escenario 1 — Blur real (REDS val)**  
Pares *(blur_real, sharp)* del conjunto oficial. El filtro de Wiener estima el kernel asumiendo movimiento horizontal (kernel_size=25).

**Escenario 2 — Blur sintético**  
Se toman imágenes *sharp* y se les aplica un kernel de movimiento conocido (`SYNTH_KERNEL_SIZE=25`, `SYNTH_ANGLE=0°`). El Wiener usa ese mismo kernel exacto — su caso más favorable.

---

## Configuración

Todos los parámetros editables están en `configs/config.py`:

| Variable | Descripción |
|---|---|
| `REDS_ROOT` | Ruta al dataset REDS descomprimido |
| `BASE_MODEL_PATH` | Ruta al `.pt` del modelo base |
| `FINETUNED_MODEL_PATH` | Ruta al `.pt` del modelo fine-tuned |
| `SYNTH_KERNEL_SIZE` | Tamaño del kernel de desenfoque sintético |
| `SYNTH_ANGLE` | Ángulo del kernel en grados (0 = horizontal) |
| `WIENER_PSF_SIZE` | Tamaño del PSF asumido por el filtro de Wiener |
| `WIENER_NOISE_VAR` | Regularización del filtro de Wiener |
| `SAMPLE_IDXS` | Índices de imágenes para visualización cualitativa |


# Modelos

Los pesos de los modelos no se incluyen en el repositorio por su tamaño.  
Se descargan automáticamente desde Google Drive al ejecutar `02_evaluation.ipynb`.

---

## Descarga manual

| Modelo | Archivo | Enlace |
|---|---|---|
| Modelo base (GOPRO pre-entrenado) | `model-1000.pt` | [Descargar](https://drive.google.com/file/d/1SoSKO1WzZyFBBS6pWHxtCtmESStvICcJ/view?usp=drive_link) |
| Modelo fine-tuned (REDS, 100 épocas) | `model-100.pt` | [Descargar](https://drive.google.com/file/d/1xIpljPUxaf4hpwgGJ55si4akbpkNo533/view?usp=drive_link) |

Coloca los archivos descargados en esta misma carpeta (`models/`) si los usas de forma local.

---

## Detalles de entrenamiento del modelo fine-tuned

| Parámetro | Valor |
|---|---|
| Modelo base | GOPRO_L1_amp (`model-1000.pt`) |
| Dataset | REDS (train: ~2.8 GB, val: ~741 MB) |
| Épocas | 100 |
| Learning rate | 1e-5 |
| Batch size | 12 |
| Patch size | 384 × 384 |
| Hardware | GPU A100 (40 GB VRAM) |
| Mixed precision | AMP activado |
| Duración aprox. | ~3.5 horas |

# Pipeline — Descripción técnica

## Arquitectura: MSResNet

La red MSResNet (Multi-Scale Residual Network) procesa la imagen en una pirámide gaussiana de 3 escalas. Cada escala aplica bloques residuales convolucionales y las predicciones se refinan de menor a mayor resolución.

```
Entrada (blur)
    │
    ├─── Escala 0: 720 × 1280  →  out[0]  ← resolución completa
    ├─── Escala 1: 360 × 640   →  out[1]
    └─── Escala 2: 180 × 320   →  out[2]
```

> **Importante:** `out[0]` es la escala de **resolución completa**. `out[-1]` es la más reducida.  
> Las métricas y visualizaciones usan siempre `out[0]`.

---

## Notebook 1 — Fine-tuning (`01_finetuning.ipynb`)

### Flujo de ejecución

```
1. Instalación: gdown
2. Descarga de datos: train_2.zip (~2.8 GB), val.zip (~741 MB), model-1000.pt
3. Clonar DeepDeblur-PyTorch y navegar a /src
4. Estructura de directorios esperada por el repo oficial:
       src/data/REDS/
           train/train_blur/  train/train_sharp/
           val/val_blur/      val/val_sharp/
5. Colocar model_best.pt en experiment/GOPRO_L1_amp/model/
6. Parches de compatibilidad (ver abajo)
7. Lanzar main.py con los argumentos de fine-tuning
```

### Parches de compatibilidad aplicados

El repositorio original usa APIs de scikit-image y PyTorch que quedaron deprecadas.  
Se aplican dos parches con `sed` antes de entrenar:

**Parche 1 — `src/data/common.py`**
```bash
sed -i 's/multichannel=True/channel_axis=-1/g' common.py
```
`multichannel=True` fue reemplazado por `channel_axis=-1` en versiones recientes de scikit-image.

**Parche 2 — `src/option.py`**
```bash
sed -i 's/args_old = torch.load(argname)/args_old = torch.load(argname, weights_only=False)/g' option.py
```
PyTorch >= 2.0 requiere `weights_only=False` para cargar objetos arbitrarios con `torch.load`.

### Comando de entrenamiento

```bash
python main.py \
    --model MSResNet \
    --pretrained experiment/GOPRO_L1_amp/model/model_best.pt \
    --save_dir GOPRO_REDS_finetune \
    --dataset REDS \
    --data_train REDS \
    --data_val REDS \
    --data_test REDS \
    --data_root /content/DeepDeblur-PyTorch/src/data/ \
    --num_workers 4 \
    --start_epoch 0 \
    --end_epoch 100 \
    --lr 1e-5 \
    --batch_size 12 \
    --amp True \
    --patch_size 384 \
    --test_every 1000
```

---

## Notebook 2 — Evaluación (`02_evaluation.ipynb`)

### Flujo de ejecución

```
1. Instalación de dependencias
2. Imports y configuración del dispositivo (CUDA / CPU)
3. Definición de la arquitectura MSResNet (réplica del repo oficial)
4. Descarga y carga de model_base y model_ft
5. Descarga y descompresión del conjunto de validación REDS
6. Definición de datasets:
       REDSDataset              → pares (blur_real, sharp)
       REDSSharpBlurredDataset  → pares (blur_sintético, sharp)
7. Definición de métricas: PSNR, SSIM, MSE
8. Escenario 1: evaluación sobre blur real
9. Escenario 2: evaluación sobre blur sintético
10. Tabla resumen global
11. Visualización cualitativa (5 paneles por ejemplo)
```

### Filtro de Wiener

Se implementa en dominio frecuencial con PSF de movimiento lineal horizontal:

```python
psf[psf_size // 2, :] = 1.0 / psf_size   # kernel de barra

H  = np.fft.fft2(psf, s=image.shape[:2])
W  = np.conj(H) / (|H|² + noise_var)     # filtro de Wiener
restored = IFFT(W · FFT(blurred_channel))
```

- **Escenario 1:** el kernel es una estimación (tamaño 25, el blur real es desconocido)
- **Escenario 2:** el kernel coincide exactamente con el usado para generar el blur sintético

### Parámetros configurables en `02_evaluation.ipynb`

| Variable | Celda | Descripción |
|---|---|---|
| `SYNTH_KERNEL_SIZE` | 5b | Tamaño del kernel de desenfoque sintético |
| `SYNTH_ANGLE` | 5b | Ángulo del kernel en grados (0 = horizontal) |
| `WIENER_PSF_SIZE` | 8c | Tamaño del PSF asumido por el filtro de Wiener |
| `WIENER_NOISE_VAR` | 8c | Parámetro de regularización del filtro de Wiener |
| `SAMPLE_IDXS` | 11a | Índices de imágenes para la visualización cualitativa |
