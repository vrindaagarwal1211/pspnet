"""
test.py
-------
Inference, evaluation, and latency profiling script for PSPNet.

Features
~~~~~~~~
- Per-image latency measurement via ``time.perf_counter()``.
- Per-class IoU and mean IoU computation.
- Confusion matrix export as a high-resolution PNG (seaborn heatmap).
- Latency histogram saved to ``outputs/``.
- Multi-scale inference (optional) for higher-quality predictions.
- Strict latency budget warning (``config.TARGET_INFERENCE_MS``).

Usage
~~~~~
    python test.py --checkpoint checkpoints/pspnet_best.pth
    python test.py --checkpoint checkpoints/pspnet_best.pth --multi-scale
    python test.py --checkpoint checkpoints/pspnet_best.pth --image path/to/img.jpg

Project : PSPNet with Pyramid Pooling
Author  : Staff ML Engineer
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

import config as cfg
from dataset import build_dataloaders
from model import PSPNet, build_model

matplotlib.use("Agg")   # Non-interactive backend — safe for headless servers

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(cfg.LOG_DIR / "test.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_for_inference(
    checkpoint_path: Path,
    device: torch.device,
    num_classes: int = cfg.NUM_CLASSES,
) -> PSPNet:
    """
    Load a PSPNet from a training checkpoint and prepare it for inference.

    The model is set to ``eval()`` mode and the auxiliary head is disabled
    (``use_aux=False``) to eliminate any latency overhead during inference.

    Parameters
    ----------
    checkpoint_path : Path
        Path to a ``.pth`` checkpoint file saved by ``train.py``.
    device : torch.device
        Inference device.
    num_classes : int
        Number of segmentation classes.

    Returns
    -------
    PSPNet
        Model ready for inference.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_model(
        num_classes=num_classes,
        pretrained_backbone=False,  # weights come from checkpoint
        freeze_backbone=False,
        use_aux=False,              # no aux head at inference → lower latency
        device=device,
    )

    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    logger.info(
        "Model loaded for inference from %s | device=%s",
        checkpoint_path, device,
    )
    return model


# ---------------------------------------------------------------------------
# Single-scale inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def _infer_single_scale(
    model: PSPNet,
    image_tensor: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    """
    Run a single forward pass and return class probability map.

    Parameters
    ----------
    image_tensor : torch.Tensor
        Preprocessed image tensor of shape ``(1, 3, H, W)``.

    Returns
    -------
    torch.Tensor
        Softmax probabilities ``(1, num_classes, H, W)``.
    """
    image_tensor = image_tensor.to(device, non_blocking=True)
    with torch.cuda.amp.autocast(enabled=use_amp):
        logits, _ = model(image_tensor)
    return F.softmax(logits, dim=1)


# ---------------------------------------------------------------------------
# Multi-scale inference (test-time augmentation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def infer_multiscale(
    model: PSPNet,
    image_tensor: torch.Tensor,
    device: torch.device,
    scales: List[float] = cfg.INFERENCE_SCALES,
    use_amp: bool = False,
) -> torch.Tensor:
    """
    Multi-scale test-time inference.

    Runs the model at multiple resolutions and averages the resulting
    probability maps (all upsampled to the original resolution).  Improves
    accuracy for large objects like Sky and Landscape at the cost of ~3× latency.

    .. note::
        This exceeds the 50 ms latency budget for most GPUs.  Enable only
        when accuracy takes priority over speed (offline evaluation).

    Parameters
    ----------
    model : PSPNet
        Model in eval mode.
    image_tensor : torch.Tensor
        Input ``(1, 3, H, W)``.
    device : torch.device
        Inference device.
    scales : List[float]
        Scaling factors to use.
    use_amp : bool
        Use AMP during forward.

    Returns
    -------
    torch.Tensor
        Averaged probability map ``(1, num_classes, H, W)``.
    """
    original_size = (image_tensor.shape[2], image_tensor.shape[3])
    probs_sum = torch.zeros(
        1, cfg.NUM_CLASSES, *original_size, device=device
    )

    for scale in scales:
        if scale != 1.0:
            scaled = F.interpolate(
                image_tensor, scale_factor=scale, mode="bilinear", align_corners=True
            )
        else:
            scaled = image_tensor

        probs = _infer_single_scale(model, scaled, device, use_amp)
        probs_upsampled = F.interpolate(
            probs, size=original_size, mode="bilinear", align_corners=True
        )
        probs_sum += probs_upsampled

    return probs_sum / len(scales)


# ---------------------------------------------------------------------------
# Preprocessing for single-image inference
# ---------------------------------------------------------------------------

def preprocess_image(image_path: Path) -> torch.Tensor:
    """
    Load and preprocess a single image for inference.

    Parameters
    ----------
    image_path : Path
        Path to the RGB image.

    Returns
    -------
    torch.Tensor
        Float tensor of shape ``(1, 3, H, W)`` normalised with ImageNet stats.
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    transform = A.Compose([
        A.Resize(height=cfg.IMAGE_HEIGHT, width=cfg.IMAGE_WIDTH),
        A.Normalize(mean=cfg.MEAN, std=cfg.STD),
        ToTensorV2(),
    ])
    tensor = transform(image=img)["image"].unsqueeze(0)   # (1, 3, H, W)
    return tensor


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_confusion_matrix(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    ignore_index: int = cfg.IGNORE_INDEX,
) -> np.ndarray:
    """
    Compute an (num_classes × num_classes) confusion matrix.

    Parameters
    ----------
    preds : np.ndarray
        Flattened predicted class IDs.
    targets : np.ndarray
        Flattened ground-truth class IDs.
    num_classes : int
        Total number of classes.
    ignore_index : int
        Class value to exclude.

    Returns
    -------
    np.ndarray
        Confusion matrix of shape ``(num_classes, num_classes)``.
    """
    valid = targets != ignore_index
    preds = preds[valid].astype(np.int64)
    targets = targets[valid].astype(np.int64)

    # Clip to valid range to prevent index errors on corrupted predictions
    preds = np.clip(preds, 0, num_classes - 1)
    targets = np.clip(targets, 0, num_classes - 1)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (targets, preds), 1)
    return cm


def iou_from_confusion_matrix(cm: np.ndarray) -> np.ndarray:
    """
    Derive per-class IoU from a confusion matrix.

    IoU_i = TP_i / (TP_i + FP_i + FN_i)

    Parameters
    ----------
    cm : np.ndarray
        Square confusion matrix of shape ``(C, C)``.

    Returns
    -------
    np.ndarray
        IoU per class ``(C,)``; NaN where class absent.
    """
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / denom, np.nan)
    return iou


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
    normalise: bool = True,
) -> None:
    """
    Render and save a seaborn heatmap of the confusion matrix.

    Parameters
    ----------
    cm : np.ndarray
        Raw confusion matrix.
    class_names : List[str]
        Display labels for rows/columns.
    output_path : Path
        Where to save the PNG file.
    normalise : bool
        If True, normalise rows to show recall percentages.
    """
    if normalise:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)
        fmt = ".2f"
        title = "Confusion Matrix (Row-normalised)"
    else:
        cm_plot = cm
        fmt = "d"
        title = "Confusion Matrix (Counts)"

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", output_path)


def save_latency_histogram(
    latencies_ms: List[float],
    output_path: Path,
    budget_ms: float = cfg.TARGET_INFERENCE_MS,
) -> None:
    """
    Plot a histogram of per-image inference latencies with a budget line.

    Parameters
    ----------
    latencies_ms : List[float]
        Per-image latency values in milliseconds.
    output_path : Path
        PNG save path.
    budget_ms : float
        Target latency budget shown as a vertical line.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(latencies_ms, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(budget_ms, color="crimson", linewidth=2, linestyle="--",
               label=f"Budget: {budget_ms:.0f} ms")
    ax.set_xlabel("Latency (ms)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Per-Image Inference Latency Distribution", fontsize=13)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Latency histogram saved → %s", output_path)


# ---------------------------------------------------------------------------
# Full test-set evaluation
# ---------------------------------------------------------------------------

def evaluate_test_set(
    model: PSPNet,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    multi_scale: bool = False,
) -> Dict[str, float]:
    """
    Run inference over the test set, collecting latency and IoU metrics.

    Parameters
    ----------
    model : PSPNet
        Loaded model in eval mode.
    loader : DataLoader
        Test DataLoader (batch_size=1 for accurate latency).
    device : torch.device
        Inference device.
    use_amp : bool
        Use AMP.
    multi_scale : bool
        Use multi-scale inference.

    Returns
    -------
    Dict[str, float]
        ``{"mIoU": ..., "mean_latency_ms": ..., **per_class_IoU}``
    """
    model.eval()

    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    latencies_ms: List[float] = []

    logger.info("Starting test-set evaluation | multi_scale=%s", multi_scale)

    for idx, batch in enumerate(loader):
        image_tensor = batch["image"]          # (1, 3, H, W)
        mask_np = batch["mask"].squeeze(0).numpy()   # (H, W)

        # ---- Measure inference latency ----
        if device.type == "cuda":
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        if multi_scale:
            probs = infer_multiscale(model, image_tensor, device, use_amp=use_amp)
        else:
            probs = _infer_single_scale(model, image_tensor, device, use_amp)

        if device.type == "cuda":
            torch.cuda.synchronize()

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1_000
        latencies_ms.append(latency_ms)

        pred_np = probs.squeeze(0).argmax(dim=0).cpu().numpy()
        all_preds.append(pred_np.ravel())
        all_targets.append(mask_np.ravel())

        if (idx + 1) % 50 == 0:
            logger.info(
                "  Processed %d/%d | running_mean_latency=%.2f ms",
                idx + 1, len(loader), np.mean(latencies_ms),
            )

    # ---- Aggregate metrics ----
    preds_flat = np.concatenate(all_preds)
    targets_flat = np.concatenate(all_targets)

    cm = compute_confusion_matrix(preds_flat, targets_flat, cfg.NUM_CLASSES)
    iou_arr = iou_from_confusion_matrix(cm)
    miou = float(np.nanmean(iou_arr))

    mean_lat = float(np.mean(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))

    # ---- Latency budget check ----
    if mean_lat > cfg.TARGET_INFERENCE_MS:
        logger.warning(
            "⚠ Mean latency %.2f ms EXCEEDS budget of %.0f ms. "
            "Consider: (1) TorchScript/TensorRT export, (2) reduce input resolution, "
            "(3) disable multi-scale inference.",
            mean_lat, cfg.TARGET_INFERENCE_MS,
        )
    else:
        logger.info(
            "✓ Mean latency %.2f ms is within budget of %.0f ms.",
            mean_lat, cfg.TARGET_INFERENCE_MS,
        )

    # ---- Per-class IoU ----
    metrics: Dict[str, float] = {"mIoU": miou, "mean_latency_ms": mean_lat, "p95_latency_ms": p95_lat}
    logger.info("=" * 60)
    logger.info("Test Results")
    logger.info("=" * 60)
    logger.info("  mIoU              : %.4f (%.2f%%)", miou, miou * 100)
    logger.info("  Mean latency      : %.2f ms", mean_lat)
    logger.info("  P95 latency       : %.2f ms", p95_lat)
    logger.info("  Per-class IoU:")
    for i, name in enumerate(cfg.CLASS_NAMES):
        cls_iou = float(iou_arr[i]) if not np.isnan(iou_arr[i]) else 0.0
        metrics[f"IoU_{name}"] = cls_iou
        logger.info("    %-15s: %.4f (%.2f%%)", name, cls_iou, cls_iou * 100)

    # ---- Sky / Landscape highlight (key success metrics) ----
    sky_iou = metrics.get("IoU_Sky", 0.0)
    land_iou = metrics.get("IoU_Landscape", 0.0)
    logger.info("=" * 60)
    logger.info("Key Success Metrics:")
    logger.info("  Sky IoU       : %.4f  | Target: ≥ 0.90 (100%% accuracy)")
    logger.info("  Landscape IoU : %.4f  | Target: ≥ 0.90 (100%% accuracy)")
    logger.info("=" * 60)

    # ---- Save artefacts ----
    output_dir = cfg.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    save_confusion_matrix(
        cm, cfg.CLASS_NAMES,
        output_dir / "confusion_matrix.png",
        normalise=True,
    )
    save_latency_histogram(
        latencies_ms, output_dir / "latency_histogram.png"
    )

    # Save raw confusion matrix (counts)
    save_confusion_matrix(
        cm, cfg.CLASS_NAMES,
        output_dir / "confusion_matrix_counts.png",
        normalise=False,
    )

    return metrics


# ---------------------------------------------------------------------------
# Single-image inference entry point
# ---------------------------------------------------------------------------

def infer_single_image(
    model: PSPNet,
    image_path: Path,
    device: torch.device,
    use_amp: bool,
    output_dir: Path,
    multi_scale: bool = False,
) -> np.ndarray:
    """
    Run inference on a single image and save a colour-coded prediction mask.

    Parameters
    ----------
    model : PSPNet
        Loaded model.
    image_path : Path
        Input image path.
    device : torch.device
        Inference device.
    use_amp : bool
        Use AMP.
    output_dir : Path
        Directory to save the coloured prediction.
    multi_scale : bool
        Use multi-scale inference.

    Returns
    -------
    np.ndarray
        Predicted class map ``(H, W)`` as uint8.
    """
    tensor = preprocess_image(image_path)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    if multi_scale:
        probs = infer_multiscale(model, tensor, device, use_amp=use_amp)
    else:
        probs = _infer_single_scale(model, tensor, device, use_amp)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_end = time.perf_counter()

    latency_ms = (t_end - t_start) * 1_000
    logger.info(
        "Single-image inference | file=%s | latency=%.2f ms",
        image_path.name, latency_ms,
    )
    if latency_ms > cfg.TARGET_INFERENCE_MS:
        logger.warning(
            "Latency %.2f ms exceeds budget %.0f ms.",
            latency_ms, cfg.TARGET_INFERENCE_MS,
        )

    pred = probs.squeeze(0).argmax(dim=0).cpu().numpy().astype(np.uint8)

    # Build colour map from config
    colour_map = np.zeros((cfg.NUM_CLASSES, 3), dtype=np.uint8)
    for name, (cls_id, rgb) in cfg.CLASS_INFO.items():
        colour_map[cls_id] = rgb

    coloured = colour_map[pred]  # (H, W, 3)
    out_path = output_dir / f"{image_path.stem}_pred.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(coloured, cv2.COLOR_RGB2BGR))
    logger.info("Prediction mask saved → %s", out_path)

    return pred


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PSPNet on the test set or run single-image inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=cfg.CHECKPOINT_DIR / cfg.BEST_CHECKPOINT_NAME,
        help="Path to checkpoint (.pth).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=cfg.DATA_ROOT,
        help="Dataset root (for test-set evaluation).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to a single image for one-shot inference.",
    )
    parser.add_argument(
        "--multi-scale",
        action="store_true",
        help=(
            "Enable multi-scale inference (more accurate, ~3× slower). "
            "Will likely exceed 50 ms budget."
        ),
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable Automatic Mixed Precision.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=cfg.OUTPUT_DIR,
        help="Directory for saving outputs (confusion matrix, histogram, masks).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point for test / inference pipeline."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.USE_AMP and not args.no_amp and device.type == "cuda"

    logger.info("Inference device: %s | AMP: %s", device, use_amp)

    model = load_model_for_inference(args.checkpoint, device)

    if args.image:
        # ---- Single-image mode ----
        infer_single_image(
            model, args.image, device, use_amp, args.output_dir, args.multi_scale
        )
    else:
        # ---- Test-set evaluation mode ----
        _, _, test_loader = build_dataloaders(data_root=args.data_root)
        evaluate_test_set(model, test_loader, device, use_amp, args.multi_scale)


if __name__ == "__main__":
    main()
