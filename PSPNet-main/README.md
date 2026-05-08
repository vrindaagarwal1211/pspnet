# PSPNet with Pyramid Pooling
### Semantic Segmentation — 10 Classes | Global Context Learning

> **Key Innovation:** The Pyramid Pooling Module (PPM) enables the model to learn global scene context — teaching it that *Sky is always above Landscape*, dramatically improving accuracy for large objects like Trees and Sky.

---

## 📁 Project Structure

```
PSPNet with Pyramid Pooling/
├── config.py          # All hyperparameters, paths, class mappings
├── dataset.py         # Dataset, DataLoader, augmentation pipeline
├── model.py           # PSPNet architecture with PPM
├── train.py           # Training loop with AMP, PolyLR, checkpointing
├── test.py            # Inference, IoU metrics, confusion matrix
├── requirements.txt   # Python dependencies
├── README.md          # This file
├── data/
│   ├── images/        # ← Place your .jpg images here
│   └── masks/         # ← Place your .png masks here (pixel = class ID)
├── checkpoints/       # Auto-created — best/last model weights
├── logs/              # Auto-created — train.log, test.log
└── outputs/           # Auto-created — confusion matrix, latency histogram
```

---

## ⚙️ Environment Setup

### 1. Create & Activate a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Requirements

```text
torch>=2.1.0
torchvision>=0.16.0
albumentations>=1.3.0
opencv-python>=4.8.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
Pillow>=10.0.0
```

> **GPU:** CUDA 11.8+ recommended. The code falls back to CPU automatically.

---

## 📂 Dataset Preparation

### Directory Layout

Images and masks must be placed under `data/`:

```
data/
├── images/
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
└── masks/
    ├── 0001.png    ← single-channel PNG, pixel value = class ID (0–9)
    ├── 0002.png
    └── ...
```

**Image stem must match mask stem** (e.g. `0001.jpg` ↔ `0001.png`).

### Class ID Mapping

| ID | Class Name | Colour (RGB) |
|----|-----------|-------------|
| 0  | Sky        | (70, 130, 180) |
| 1  | Landscape  | (34, 139, 34)  |
| 2  | Tree       | (0, 100, 0)    |
| 3  | Road       | (128, 64, 0)   |
| 4  | Building   | (70, 70, 70)   |
| 5  | Water      | (0, 0, 255)    |
| 6  | Person     | (255, 0, 0)    |
| 7  | Vehicle    | (0, 0, 142)    |
| 8  | Animal     | (220, 20, 60)  |
| 9  | Background | (0, 0, 0)      |

> Pixels with value `255` are treated as **ignore index** (unlabelled).

### Automatic Split

The dataset is split automatically:
- **Train:** 70% | **Validation:** 15% | **Test:** 15%

No manual splitting needed.

---

## 🚀 Training

### Basic Training

```bash
python train.py
```

### Custom Hyperparameters (CLI Overrides)

```bash
# Change epochs and batch size
python train.py --epochs 100 --batch-size 4

# Change learning rate
python train.py --lr 0.005

# Disable AMP (slower, for debugging)
python train.py --no-amp

# Freeze backbone for initial training
python train.py --freeze-backbone

# Resume from checkpoint
python train.py --resume checkpoints/pspnet_last.pth

# Verbose debug logging
python train.py --log-level DEBUG
```

### What Happens During Training

1. **Epoch loop** runs for `--epochs` iterations
2. **PolyLR scheduler** decays the learning rate as `lr × (1 - iter/total)^0.9`
3. **Auxiliary loss** from ResNet layer3 is added: `total_loss = main + 0.4 × aux`
4. **Best checkpoint** is saved whenever validation mIoU improves
5. Logs are written to `logs/train.log` every 10 batches

### Training Output (Example)

```
2024-01-15 10:23:41 | INFO | train | Epoch 001 | Batch 0010/0320 | loss=1.8432 | main=1.5123 | aux=0.8274 | lr=0.001234 | 0.42s/batch
2024-01-15 10:24:53 | INFO | train | Validation | val_loss=1.7234 | mIoU=0.4231 | Sky_IoU=0.8912 | Landscape_IoU=0.7654
2024-01-15 10:24:53 | INFO | train | ★ New best mIoU: 0.4231
```

---

## 🧪 Evaluation (Test Set)

### Full Test-Set Evaluation

```bash
python test.py --checkpoint checkpoints/pspnet_best.pth
```

### Multi-Scale Inference (Higher Accuracy)

```bash
# Uses scales [0.75, 1.0, 1.25] — improves Sky/Landscape accuracy
# Note: ~3× slower, exceeds 50ms latency budget
python test.py --checkpoint checkpoints/pspnet_best.pth --multi-scale
```

### Single-Image Inference

```bash
python test.py --checkpoint checkpoints/pspnet_best.pth --image path/to/photo.jpg
```

The predicted mask is saved to `outputs/photo_pred.png` with RGB colour coding.

### Outputs Generated

| File | Description |
|------|-------------|
| `outputs/confusion_matrix.png` | Row-normalised confusion matrix heatmap |
| `outputs/confusion_matrix_counts.png` | Raw count confusion matrix |
| `outputs/latency_histogram.png` | Per-image latency distribution |
| `outputs/<stem>_pred.png` | Colour-coded prediction mask (single image mode) |
| `logs/test.log` | Full evaluation log with per-class IoU |

---

## 📊 Expected Performance

| Metric | Target | Notes |
|--------|--------|-------|
| Sky IoU | ≥ 0.90 | Global pooling captures sky position reliably |
| Landscape IoU | ≥ 0.90 | PPM context helps distinguish from ground objects |
| mIoU | > 0.65 | Across all 10 classes |
| Inference latency | < 50 ms | Single-scale on GPU; multi-scale will exceed |

---

## 🏗️ Architecture Deep Dive

### Why PSPNet for Global Context?

Standard CNNs are limited to a receptive field determined by their kernel stack. Without explicit global context, a pixel-level classifier cannot know that "this blue region is Sky, not Water" unless it has seen the full image.

**PSPNet's solution:** The Pyramid Pooling Module pools at 4 scales:

| Pool Size | Captures |
|-----------|---------|
| 1 × 1 | Full-image global average (scene-level semantics) |
| 2 × 2 | Quadrant-level context |
| 3 × 3 | Sub-region context |
| 6 × 6 | Fine-grained local context |

These four representations are concatenated with the local ResNet features, giving the final classifier access to both "where in the scene is this?" and "what texture/colour does this pixel have?"

### Auxiliary Loss

An auxiliary classification head is attached to **ResNet layer3**. During training:

```
total_loss = CrossEntropy(main_output, mask) + 0.4 × CrossEntropy(aux_output, mask)
```

This guides gradients deeper into the backbone during early training, stabilising convergence.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|---------|
| `CUDA out of memory` | Reduce `BATCH_SIZE` in `config.py` or add `--batch-size 2` |
| `FileNotFoundError: data/images` | Create `data/images/` and `data/masks/` and add files |
| Slow training | Ensure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"` |
| Low Sky IoU | Increase epochs; ensure sky pixels are correctly labelled (class 0) |
| `ModuleNotFoundError: albumentations` | Run `pip install -r requirements.txt` |

---

## 📚 References

1. Zhao, H., et al. **"Pyramid Scene Parsing Network"** — CVPR 2017. [[arXiv]](https://arxiv.org/abs/1612.01105)
2. He, K., et al. **"Deep Residual Learning for Image Recognition"** — CVPR 2016.
3. Buslaev, A., et al. **"Albumentations: Fast and Flexible Image Augmentations"** — Information 2020.

---

*Built with PyTorch · Designed for production-quality semantic segmentation*
