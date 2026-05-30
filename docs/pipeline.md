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
