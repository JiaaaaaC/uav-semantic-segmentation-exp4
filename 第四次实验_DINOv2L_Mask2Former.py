"""
第四次实验：DINOv2-L + Mask2Former 架构级升级

直接在 PyCharm 中运行本文件。默认执行完整实验并自动断点续训；Codex 的短流程检查通过环境变量
UAV_DINO_SMOKE=1 触发，不需要也不建议用户设置命令行参数。

完整流程：
1. 只读检查官方 train/mask/test_1，统计类别和视觉域特征；
2. 构建 Pseudo-Domain Hold-out + Random-val（Domain-val 优先选模）；
3. DINOv2-L + 官方 Mask2Former 解码器监督训练；
4. 多尺度/Flip/空间可靠性过滤生成 pseudo_v1；
5. EMA Teacher-Student 训练；
6. 仅当 V2 的置信度、一致率和有效率均明确改善时做一次短 Fine-tune；
7. 单一最佳 EMA 模型生成 single 与同模型 multi-scale/flip TTA 两个提交。

原始图像和 Mask 永远只读。所有输出只写入本实验 results/。
"""

from __future__ import annotations

import copy
import csv
import gc
import importlib.util
import itertools
import json
import math
import os
import random
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


# =============================================================================
# 固定配置：PyCharm 直接运行
# =============================================================================
SEED = 2026
OFFICIAL_SCORES = {"experiment_1": 59.552158, "experiment_2": 63.436950, "experiment_3": 64.367924}

LARGE_MODEL_ID = "facebook/dinov2-large"
BASE_MODEL_ID = "facebook/dinov2-base"
PREFERRED_VARIANT = "large"
ALLOW_BASE_FALLBACK_AFTER_CONFIRMED_OOM = True

ORIGINAL_IGNORE_ID = 0
INTERNAL_IGNORE_ID = 255
NUM_CLASSES = 8
CLASS_NAMES = ("Background", "Building", "Road", "Water", "Wasteland", "Forest", "Farmland", "Vehicle")
PRIORITY_CLASS_IDS = (7, 4, 3, 6)  # internal: Vehicle, Wasteland, Water, Farmland

CROP_SIZE = 768
RANDOM_SCALE_RANGE = (0.70, 1.50)
CLASS_AWARE_CROP_PROBABILITY = 0.75
CLASS_AWARE_TRIES = 6
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
NUM_WORKERS = min(4, os.cpu_count() or 1)
EVAL_WORKERS = min(2, os.cpu_count() or 1)
USE_AMP = True
PREFER_BF16 = True
REQUIRE_CUDA = True
USE_GRADIENT_CHECKPOINTING = False  # 8GB 实测有余量，关闭重计算以提高训练吞吐

DOMAIN_CLUSTERS = 8
DOMAIN_VAL_TARGET = 0.10
RANDOM_VAL_FRACTION = 0.04
DOMAIN_STYLE_TRIALS = 160

# 针对 RTX 5060 Laptop 8GB：恢复完整训练轮数；通过整图推理和关闭无必要重计算提速。
SUPERVISED_EPOCHS = 24
SEMISUPERVISED_EPOCHS = 8
OPTIONAL_V2_EPOCHS = 3
VALIDATION_INTERVAL = 1
ENABLE_EARLY_STOPPING = False  # 本实验按约定完整训练24/8/3轮，仍按val保存最佳权重
EARLY_STOPPING_PATIENCE = 3  # 按“验证次数”计数，不是原始 epoch 数
EARLY_STOPPING_MIN_DELTA = 1e-4
HEAD_LR = 2.0e-4
BACKBONE_LR = 1.0e-5
LAYERWISE_LR_DECAY = 0.80
WEIGHT_DECAY = 0.05
POLY_POWER = 0.9
LR_WARMUP_UPDATES = 500
EMA_DECAY = 0.999
EMA_SCHEDULE_VERSION = "fp32_warmup_v2"
EMA_DIAGNOSTIC_EPOCHS = 2
EMA_MAX_ALLOWED_MIOU_GAP = 0.08

CE_RATIO = 0.65
LOVASZ_RATIO = 0.30
MASK2FORMER_RATIO = 0.03
QUERY_FUSION_MAX = 0.20
QUERY_FUSION_INITIAL = 0.05
CLASS_WEIGHT_MIN = 0.75
CLASS_WEIGHT_MAX = 1.60
RCS_MAX_BOOST = 2.50
RCS_UNIQUE_COVERAGE = 0.85

NOISE_WARMUP_EPOCHS = 5
NOISE_CHECK_INTERVAL = 4
NOISE_CONFIDENCE = 0.985
NOISE_REQUIRED_EPOCHS = 3
NOISE_GRID = 64
NOISE_UPDATE_SIZE = 96

PSEUDO_SCALES = (0.75, 1.00, 1.25)
PSEUDO_USE_FLIP = True
PSEUDO_WEIGHT_RANGE = (0.15, 0.45)
PSEUDO_SAMPLE_FRACTION = 0.20
PSEUDO_MIN_IMAGE_VALID_RATIO = 0.08
PSEUDO_THRESHOLD_MIN = 0.80
PSEUDO_THRESHOLD_MAX = 0.97
PSEUDO_ONLINE_CONFIDENCE = 0.85
MIN_RANDOM_MIOU_FOR_PSEUDO = 0.55
MIN_DOMAIN_MIOU_FOR_PSEUDO = 0.25
V2_MIN_CONFIDENCE_GAIN = 0.001
V2_MIN_CONSISTENCY_GAIN = 0.003
V2_MIN_VALID_RATIO_GAIN = 0.005

TILE_SIZE = 768
TILE_OVERLAP = 256
DIRECT_INFERENCE_MAX_SIDE = 1024  # 本机实测 1024 整图仅 3.57GB，可替代 4 个滑窗
VALIDATION_LOSS_SIZE = 256  # 仅 val loss 趋势降采样；mIoU/per-class IoU 始终按完整1024统计
TTA_SCALES = (0.75, 1.00, 1.25)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"
PSEUDO_V1_DIR = RESULTS_DIR / "pseudo_v1"
PSEUDO_V2_DIR = RESULTS_DIR / "pseudo_v2"
PRED_SINGLE_DIR = RESULTS_DIR / "predictions_single"
PRED_TTA_DIR = RESULTS_DIR / "predictions_tta"
BEST_SUPERVISED_PATH = RESULTS_DIR / "best_supervised.pth"
BEST_EMA_PATH = RESULTS_DIR / "best_ema.pth"
BEST_EMA_V1_PATH = RESULTS_DIR / "best_ema_v1.pth"
SUBMISSION_SINGLE_PATH = RESULTS_DIR / "submission_single.zip"
SUBMISSION_TTA_PATH = RESULTS_DIR / "submission_tta.zip"
DATASET_STATS_CACHE = RESULTS_DIR / "dataset_stats.npz"
DOMAIN_FEATURE_CACHE = RESULTS_DIR / "domain_features.npz"
HARDWARE_PROFILE_PATH = RESULTS_DIR / "hardware_profile.json"
RESUME_CHECKPOINT_PATH = RESULTS_DIR / "training_resume.pth"
PIPELINE_STATE_PATH = RESULTS_DIR / "pipeline_state.json"
RUN_SIGNATURE = "rtx5060_dinov2l_hybridfpn_fp32ema_balanceddomain_24_8_3_v3"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
IMAGENET_MEAN = np_mean = (0.485, 0.456, 0.406)
IMAGENET_STD = np_std = (0.229, 0.224, 0.225)


def check_dependencies() -> None:
    requirements = {
        "torch": "torch", "numpy": "numpy", "PIL": "pillow", "matplotlib": "matplotlib",
        "tqdm": "tqdm", "transformers": "transformers", "sklearn": "scikit-learn",
        "scipy": "scipy", "cv2": "opencv-python",
    }
    missing = [package for module, package in requirements.items() if importlib.util.find_spec(module) is None]
    if missing:
        raise SystemExit(
            "当前 PyCharm 解释器缺少依赖：" + ", ".join(missing) +
            "\n本脚本不会自动修改环境。请确认使用此前可正常训练的 Python 3.11 解释器。"
        )


check_dependencies()

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm
from transformers import (
    Dinov2Backbone,
    Dinov2Config,
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
)
from transformers.modeling_outputs import BackboneOutput
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    mask_path: Path
    is_pseudo: bool
    real_index: int


@dataclass(frozen=True)
class PseudoRecord:
    image_path: Path
    mask_path: Path
    valid_ratio: float


@dataclass(frozen=True)
class VariantSpec:
    name: str
    model_id: str
    hidden_size: int
    layers: int
    out_indices: tuple[int, int, int, int]
    train_from_layer: int


VARIANTS = {
    "large": VariantSpec("large", LARGE_MODEL_ID, 1024, 24, (6, 12, 18, 24), 20),
    "base": VariantSpec("base", BASE_MODEL_ID, 768, 12, (3, 6, 9, 12), 9),
}


def create_output_directories() -> None:
    for directory in (RESULTS_DIR, PSEUDO_V1_DIR, PSEUDO_V2_DIR, PRED_SINGLE_DIR, PRED_TTA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def atomic_json_save(data: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def atomic_torch_save(data: dict, path: Path) -> None:
    """先完整写临时文件再替换，避免断电留下半个 checkpoint。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def load_pipeline_state() -> dict:
    if not PIPELINE_STATE_PATH.is_file():
        return {"run_signature": RUN_SIGNATURE, "completed_phases": {}}
    state = json.loads(PIPELINE_STATE_PATH.read_text(encoding="utf-8"))
    if state.get("run_signature") != RUN_SIGNATURE:
        raise RuntimeError(
            "检测到与当前配置不兼容的 pipeline_state.json。为防止错误续训，脚本已停止；"
            "请先人工备份第四次实验 results 后再处理该状态文件。"
        )
    state.setdefault("completed_phases", {})
    return state


def mark_phase_completed(state: dict, phase: str, extra: dict | None = None) -> None:
    state["completed_phases"][phase] = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})
    }
    atomic_json_save(state, PIPELINE_STATE_PATH)


def phase_is_completed(state: dict, phase: str, required_path: Path | None = None) -> bool:
    completed = phase in state.get("completed_phases", {})
    return completed and (required_path is None or required_path.exists())


def natural_key(path: Path) -> tuple:
    return tuple(int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name))


def list_images(directory: Path) -> list[Path]:
    return sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=natural_key,
    )


def find_data_directories() -> tuple[Path, Path, Path]:
    candidates = [
        (PROJECT_ROOT / "数据/train/train/images", PROJECT_ROOT / "数据/train/train/masks", PROJECT_ROOT / "数据/test_1/images"),
        (PROJECT_ROOT / "数据/train/images", PROJECT_ROOT / "数据/train/masks", PROJECT_ROOT / "数据/test_1/images"),
        (PROJECT_ROOT / "train/images", PROJECT_ROOT / "train/masks", PROJECT_ROOT / "test_1/images"),
    ]
    for image_dir, mask_dir, test_dir in candidates:
        if image_dir.is_dir() and mask_dir.is_dir() and test_dir.is_dir():
            return image_dir, mask_dir, test_dir
    raise FileNotFoundError("未找到 train/images、train/masks 或 test_1/images。")


def validate_data(image_dir: Path, mask_dir: Path, test_dir: Path, full_scan: bool = True):
    images, masks, tests = list_images(image_dir), list_images(mask_dir), list_images(test_dir)
    image_map, mask_map = {p.stem: p for p in images}, {p.stem: p for p in masks}
    if not images or not masks or not tests or image_map.keys() != mask_map.keys():
        raise RuntimeError("训练图/Mask 不完整或无法按 stem 一一对应。")
    if len(image_map) != len(images) or len(mask_map) != len(masks):
        raise RuntimeError("训练图或 Mask 存在重复 stem。")
    images = sorted(image_map.values(), key=natural_key)
    masks = [mask_map[p.stem] for p in images]
    train_indices = range(len(images)) if full_scan else sorted({0, len(images)//4, len(images)//2, len(images)-1})
    for index in tqdm(train_indices, desc="检查 train/mask", leave=False, dynamic_ncols=True):
        with Image.open(images[index]) as image, Image.open(masks[index]) as mask:
            if image.mode != "RGB" or image.size != (1024, 1024):
                raise RuntimeError(f"训练图格式错误：{images[index].name} {image.mode} {image.size}")
            if mask.mode != "L" or mask.size != image.size:
                raise RuntimeError(f"Mask 格式错误：{masks[index].name} {mask.mode} {mask.size}")
            ids = np.unique(np.asarray(mask, dtype=np.uint8))
            if np.any(ids > 8):
                raise RuntimeError(f"Mask ID 越界：{masks[index].name} {ids.tolist()}")
    test_indices = range(len(tests)) if full_scan else sorted({0, len(tests)//2, len(tests)-1})
    for index in tqdm(test_indices, desc="检查 test_1", leave=False, dynamic_ncols=True):
        with Image.open(tests[index]) as image:
            if image.mode != "RGB" or image.size != (1024, 1024):
                raise RuntimeError(f"test_1 格式错误：{tests[index].name} {image.mode} {image.size}")
    print(f"数据检查通过：train/mask={len(images)} 对，test_1={len(tests)} 张。")
    return images, masks, tests


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def choose_device() -> torch.device:
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        p = torch.cuda.get_device_properties(device)
        print(f"GPU：{p.name} | 显存 {p.total_memory/1024**3:.2f} GB | BF16={torch.cuda.is_bf16_supported()}")
        return device
    if REQUIRE_CUDA:
        raise RuntimeError("当前解释器无法使用 CUDA；为避免 CPU 长时间训练，脚本已停止。")
    return torch.device("cpu")


def amp_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "cuda" and PREFER_BF16 and torch.cuda.is_bf16_supported() else torch.float16


def compute_dataset_statistics(mask_paths: Sequence[Path]) -> tuple[np.ndarray, np.ndarray]:
    filenames = np.asarray([p.name for p in mask_paths])
    if DATASET_STATS_CACHE.is_file():
        cache = np.load(DATASET_STATS_CACHE, allow_pickle=False)
        if np.array_equal(cache["filenames"], filenames):
            return cache["per_image_counts"].astype(np.int64), cache["ignore_counts"].astype(np.int64)
    # 复用第三次实验的只读缓存，避免重复扫描；不依赖它时仍可自行统计。
    old_cache = PROJECT_ROOT / "第三次实验_SegFormerB2_半监督增强/results/dataset_stats.npz"
    if old_cache.is_file():
        cache = np.load(old_cache, allow_pickle=False)
        if np.array_equal(cache["filenames"], filenames):
            counts = cache["per_image_counts"].astype(np.int64)
            ignores = cache["ignore_counts"].astype(np.int64)
            np.savez_compressed(DATASET_STATS_CACHE, filenames=filenames, per_image_counts=counts, ignore_counts=ignores)
            return counts, ignores
    counts = np.zeros((len(mask_paths), NUM_CLASSES), dtype=np.int64)
    ignores = np.zeros(len(mask_paths), dtype=np.int64)
    for i, path in enumerate(tqdm(mask_paths, desc="统计类别像素", dynamic_ncols=True)):
        with Image.open(path) as mask:
            hist = np.bincount(np.asarray(mask, dtype=np.uint8).ravel(), minlength=256)
        if np.any(hist[9:]):
            raise RuntimeError(f"非法 Mask ID：{path}")
        ignores[i], counts[i] = hist[0], hist[1:9]
    np.savez_compressed(DATASET_STATS_CACHE, filenames=filenames, per_image_counts=counts, ignore_counts=ignores)
    return counts, ignores


def visual_feature(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        a = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    rgb_mean, rgb_std = a.mean((0, 1)), a.std((0, 1))
    maximum, minimum = a.max(2), a.min(2)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    nonzero = delta > 1e-6
    red = (maximum == a[:, :, 0]) & nonzero
    green = (maximum == a[:, :, 1]) & nonzero
    blue = (maximum == a[:, :, 2]) & nonzero
    hue[red] = ((a[:, :, 1][red] - a[:, :, 2][red]) / delta[red]) % 6
    hue[green] = (a[:, :, 2][green] - a[:, :, 0][green]) / delta[green] + 2
    hue[blue] = (a[:, :, 0][blue] - a[:, :, 1][blue]) / delta[blue] + 4
    hue /= 6
    saturation = np.zeros_like(maximum)
    np.divide(delta, maximum, out=saturation, where=maximum > 1e-6)
    hsv_stats = np.asarray([hue.mean(), saturation.mean(), maximum.mean(), hue.std(), saturation.std(), maximum.std()])
    histograms = np.concatenate([np.histogram(a[:, :, c], bins=8, range=(0, 1))[0] / a[:, :, c].size for c in range(3)])
    gray = 0.299*a[:, :, 0] + 0.587*a[:, :, 1] + 0.114*a[:, :, 2]
    gx, gy = np.diff(gray, axis=1), np.diff(gray, axis=0)
    gradient = np.sqrt(gx[:-1]**2 + gy[:, :-1]**2)
    laplacian = -4*gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    texture = np.asarray([gray.mean(), gray.std(), np.quantile(gray, .9)-np.quantile(gray, .1), gradient.mean(), gradient.std(), laplacian.var()])
    return np.concatenate([rgb_mean, rgb_std, hsv_stats, histograms, texture]).astype(np.float32)


def compute_domain_features(train_paths: Sequence[Path], test_paths: Sequence[Path]) -> tuple[np.ndarray, np.ndarray]:
    train_names, test_names = np.asarray([p.name for p in train_paths]), np.asarray([p.name for p in test_paths])
    if DOMAIN_FEATURE_CACHE.is_file():
        cache = np.load(DOMAIN_FEATURE_CACHE, allow_pickle=False)
        if np.array_equal(cache["train_names"], train_names) and np.array_equal(cache["test_names"], test_names):
            return cache["train_features"], cache["test_features"]
    train_features = np.stack([visual_feature(p) for p in tqdm(train_paths, desc="训练域视觉统计", dynamic_ncols=True)])
    test_features = np.stack([visual_feature(p) for p in tqdm(test_paths, desc="test_1 域视觉统计", dynamic_ncols=True)])
    np.savez_compressed(
        DOMAIN_FEATURE_CACHE, train_names=train_names, test_names=test_names,
        train_features=train_features, test_features=test_features,
    )
    return train_features, test_features


def allocate_cluster_quotas(total: int, weights: np.ndarray, capacities: np.ndarray) -> np.ndarray:
    """按 test_1 域比例分配验证配额，同时保证每个非空视觉簇都有代表。"""
    weights = np.asarray(weights, np.float64).clip(min=0)
    weights = weights / max(weights.sum(), 1e-12)
    raw = weights * total
    quotas = np.minimum(np.floor(raw).astype(int), capacities)
    nonempty = np.flatnonzero(capacities > 0)
    if total >= len(nonempty):
        quotas[nonempty] = np.maximum(quotas[nonempty], 1)
    while quotas.sum() < total:
        candidates = np.flatnonzero(quotas < capacities)
        if not len(candidates):
            break
        priority = raw[candidates] - quotas[candidates]
        quotas[candidates[int(np.argmax(priority))]] += 1
    while quotas.sum() > total:
        candidates = np.flatnonzero(quotas > 1)
        if not len(candidates):
            candidates = np.flatnonzero(quotas > 0)
        priority = quotas[candidates] - raw[candidates]
        quotas[candidates[int(np.argmax(priority))]] -= 1
    return quotas


def distribution_penalty(indices: np.ndarray, per_image_counts: np.ndarray, reference: np.ndarray) -> float:
    counts = per_image_counts[indices].sum(0).astype(np.float64)
    fraction = counts / max(counts.sum(), 1.0)
    pixel_penalty = float(np.mean(np.abs(np.log((fraction + 1e-5) / (reference + 1e-5)))))
    selected_presence = (per_image_counts[indices] > 0).mean(0)
    global_presence = (per_image_counts > 0).mean(0)
    presence_penalty = float(np.mean(np.abs(selected_presence - global_presence)))
    return pixel_penalty + 0.75 * presence_penalty


def select_balanced_domain_tail(
    train_scaled: np.ndarray,
    test_scaled: np.ndarray,
    train_domains: np.ndarray,
    test_domains: np.ndarray,
    centers: np.ndarray,
    per_image_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """选择与 test_1 域构成相符、但位于训练视觉分布尾部的 class-balanced 验证样本。"""
    cluster_count = len(centers)
    train_hist = np.bincount(train_domains, minlength=cluster_count).astype(np.float64)
    test_hist = np.bincount(test_domains, minlength=cluster_count).astype(np.float64)
    # test_1 是目标域，因此配额以 test_1 为主；少量训练域平滑避免极小簇主导。
    quota_weights = 0.70 * (test_hist + 1) / (test_hist.sum() + cluster_count)
    quota_weights += 0.30 * train_hist / train_hist.sum()
    total = max(cluster_count, int(round(len(train_domains) * DOMAIN_VAL_TARGET)))
    quotas = allocate_cluster_quotas(total, quota_weights, train_hist.astype(int))

    style_score = np.zeros(len(train_domains), dtype=np.float64)
    for cluster in range(cluster_count):
        members = np.flatnonzero(train_domains == cluster)
        if not len(members):
            continue
        outlier = np.linalg.norm(train_scaled[members] - centers[cluster], axis=1)
        target_members = test_scaled[test_domains == cluster]
        target_center = target_members.mean(0) if len(target_members) else centers[cluster]
        target_distance = np.linalg.norm(train_scaled[members] - target_center, axis=1)

        def minmax(values):
            spread = float(values.max() - values.min())
            return (values - values.min()) / spread if spread > 1e-12 else np.zeros_like(values)

        # 视觉尾部占主要权重，同时优先靠近同簇 test_1 风格的样本。
        style_score[members] = 0.65 * minmax(outlier) + 0.35 * (1.0 - minmax(target_distance))

    all_counts = per_image_counts.sum(0).astype(np.float64)
    reference = all_counts / all_counts.sum()
    rarity = np.sqrt(reference.max() / np.maximum(reference, 1e-12))
    rarity = np.clip(rarity / rarity.mean(), 1.0, 2.0)
    image_rare_bonus = np.where(per_image_counts > 0, rarity[None, :], 0).max(1)
    rng = np.random.default_rng(SEED + 404)
    best_indices, best_objective = None, -float("inf")
    for _ in range(DOMAIN_STYLE_TRIALS):
        chosen = []
        for cluster, quota in enumerate(quotas):
            members = np.flatnonzero(train_domains == cluster)
            if quota <= 0:
                continue
            probability = np.exp(1.6 * style_score[members]) * (1.0 + 0.12 * (image_rare_bonus[members] - 1.0))
            probability /= probability.sum()
            chosen.extend(rng.choice(members, size=int(quota), replace=False, p=probability).tolist())
        candidate = np.asarray(sorted(chosen), dtype=np.int64)
        objective = float(style_score[candidate].mean()) - 0.55 * distribution_penalty(candidate, per_image_counts, reference)
        if objective > best_objective:
            best_objective, best_indices = objective, candidate
    if best_indices is None or len(best_indices) != total:
        raise RuntimeError("无法构建平衡的 Pseudo-Domain validation。")
    return best_indices, style_score, quotas


def select_balanced_random_val(remaining: np.ndarray, per_image_counts: np.ndarray, count: int) -> np.ndarray:
    reference_counts = per_image_counts.sum(0).astype(np.float64)
    reference = reference_counts / reference_counts.sum()
    rng = np.random.default_rng(SEED + 505)
    best, best_penalty = None, float("inf")
    for _ in range(120):
        candidate = np.sort(rng.choice(remaining, size=count, replace=False))
        penalty = distribution_penalty(candidate, per_image_counts, reference)
        if penalty < best_penalty:
            best, best_penalty = candidate, penalty
    return best


def build_domain_splits(
    image_paths: Sequence[Path], per_image_counts: np.ndarray, train_features: np.ndarray, test_features: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaler = StandardScaler().fit(train_features)
    train_scaled, test_scaled = scaler.transform(train_features), scaler.transform(test_features)
    kmeans = MiniBatchKMeans(n_clusters=DOMAIN_CLUSTERS, random_state=SEED, batch_size=512, n_init=10).fit(train_scaled)
    train_domains, test_domains = kmeans.predict(train_scaled), kmeans.predict(test_scaled)
    domain_val, style_score, quotas = select_balanced_domain_tail(
        train_scaled, test_scaled, train_domains, test_domains, kmeans.cluster_centers_, per_image_counts
    )
    remaining = np.setdiff1d(np.arange(len(image_paths)), domain_val, assume_unique=False)
    random_count = max(1, int(round(len(image_paths) * RANDOM_VAL_FRACTION)))
    random_val = select_balanced_random_val(remaining, per_image_counts, random_count)
    train_indices = np.setdiff1d(remaining, random_val, assume_unique=False)

    split = np.full(len(image_paths), "train", dtype=object)
    split[domain_val], split[random_val] = "domain_val", "random_val"
    with (RESULTS_DIR / "domain_split.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "split", "pseudo_domain", "domain_tail_score", "dominant_class_original_id"])
        for i, path in enumerate(image_paths):
            writer.writerow([path.name, split[i], int(train_domains[i]), f"{style_score[i]:.8f}", int(per_image_counts[i].argmax()) + 1])

    train_dist = np.bincount(train_domains, minlength=DOMAIN_CLUSTERS) / len(train_domains)
    test_dist = np.bincount(test_domains, minlength=DOMAIN_CLUSTERS) / len(test_domains)
    with (RESULTS_DIR / "domain_distribution.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["pseudo_domain", "train_images", "train_fraction", "test_1_images", "test_1_fraction", "domain_val_quota"])
        for i in range(DOMAIN_CLUSTERS):
            writer.writerow([i, int((train_domains == i).sum()), f"{train_dist[i]:.8f}", int((test_domains == i).sum()), f"{test_dist[i]:.8f}", int(quotas[i])])
    with (RESULTS_DIR / "validation_class_distribution.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["original_id", "class_name", "all_fraction", "train_fraction", "domain_val_fraction", "random_val_fraction", "domain_val_images", "random_val_images"])
        splits = [np.arange(len(image_paths)), train_indices, domain_val, random_val]
        fractions = []
        for indices in splits:
            counts = per_image_counts[indices].sum(0).astype(np.float64); fractions.append(counts / counts.sum())
        for c, name in enumerate(CLASS_NAMES):
            writer.writerow([c + 1, name, *[f"{fraction[c]:.10f}" for fraction in fractions], int((per_image_counts[domain_val, c] > 0).sum()), int((per_image_counts[random_val, c] > 0).sum())])
    print(f"Pseudo-Domain split：train={len(train_indices)}, domain-val={len(domain_val)}, random-val={len(random_val)}；domain-val 按 test_1 域比例取各簇视觉尾部并约束类别分布。")
    return train_indices, domain_val, random_val


def save_class_statistics(
    per_image_counts: np.ndarray, ignore_counts: np.ndarray, train_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_counts, train_counts = per_image_counts.sum(0), per_image_counts[train_indices].sum(0)
    frequencies = train_counts / max(train_counts.sum(), 1)
    raw_weights = 1 / np.power(np.maximum(frequencies, 1e-12), 0.20)
    class_weights = np.clip(raw_weights/raw_weights.mean(), CLASS_WEIGHT_MIN, CLASS_WEIGHT_MAX).astype(np.float32)
    boosts = np.clip(np.sqrt(frequencies.max()/np.maximum(frequencies, 1e-12)), 1.0, RCS_MAX_BOOST)
    presence = per_image_counts[train_indices] > 0
    sample_weights = np.where(presence, boosts[None, :], 0).max(1)
    sample_weights[sample_weights <= 0] = 1
    crop_weights = 1/np.sqrt(np.maximum(frequencies, 1e-12)); crop_weights /= crop_weights.max()
    with (RESULTS_DIR / "class_pixel_stats.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["original_id", "internal_id", "class_name", "all_pixels", "all_fraction", "images_present", "image_fraction", "mild_ce_weight", "sampling_boost"])
        for c, name in enumerate(CLASS_NAMES):
            writer.writerow([c+1, c, name, int(all_counts[c]), f"{all_counts[c]/all_counts.sum():.10f}", int((per_image_counts[:, c]>0).sum()), f"{(per_image_counts[:, c]>0).mean():.10f}", f"{class_weights[c]:.6f}", f"{boosts[c]:.6f}"])
    return class_weights, sample_weights.astype(np.float64), crop_weights.astype(np.float32)


def map_mask_to_internal(mask: Image.Image) -> Image.Image:
    a = np.asarray(mask, dtype=np.uint8)
    out = np.full(a.shape, INTERNAL_IGNORE_ID, dtype=np.uint8)
    valid = (a >= 1) & (a <= 8)
    out[valid] = a[valid] - 1
    return Image.fromarray(out)


def base_coordinate_map(width: int = 1024, height: int = 1024) -> Image.Image:
    y = np.arange(height, dtype=np.int32) * NOISE_GRID // height
    x = np.arange(width, dtype=np.int32) * NOISE_GRID // width
    return Image.fromarray((y[:, None]*NOISE_GRID+x[None, :]).astype(np.int32), mode="I")


def choose_class_aware_crop(mask: Image.Image, crop_weights: np.ndarray) -> tuple[int, int]:
    width, height = mask.size
    if random.random() >= CLASS_AWARE_CROP_PROBABILITY:
        return random.randint(0, width-CROP_SIZE), random.randint(0, height-CROP_SIZE)
    a = np.asarray(mask, dtype=np.uint8)
    available = [c for c in PRIORITY_CLASS_IDS if np.any(a == c)]
    if not available:
        return random.randint(0, width-CROP_SIZE), random.randint(0, height-CROP_SIZE)
    weights = np.asarray([crop_weights[c] for c in available], dtype=np.float64); weights /= weights.sum()
    target = int(np.random.choice(available, p=weights))
    locations = np.argwhere(a == target)
    best = (0, 0, -1)
    for _ in range(CLASS_AWARE_TRIES):
        y, x = locations[random.randrange(len(locations))]
        left = random.randint(max(0, int(x)-CROP_SIZE+1), min(int(x), width-CROP_SIZE))
        top = random.randint(max(0, int(y)-CROP_SIZE+1), min(int(y), height-CROP_SIZE))
        pixels = int(np.count_nonzero(a[top:top+CROP_SIZE, left:left+CROP_SIZE] == target))
        if pixels > best[2]:
            best = (left, top, pixels)
    return best[0], best[1]


def shared_geometry(image: Image.Image, mask: Image.Image, coordinates: Image.Image, crop_weights: np.ndarray):
    scale = random.uniform(*RANDOM_SCALE_RANGE)
    width, height = max(CROP_SIZE, round(image.width*scale)), max(CROP_SIZE, round(image.height*scale))
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    mask = mask.resize((width, height), Image.Resampling.NEAREST)
    coordinates = coordinates.resize((width, height), Image.Resampling.NEAREST)
    left, top = choose_class_aware_crop(mask, crop_weights)
    box = (left, top, left+CROP_SIZE, top+CROP_SIZE)
    image, mask, coordinates = image.crop(box), mask.crop(box), coordinates.crop(box)
    if random.random() < .5:
        image, mask, coordinates = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT), coordinates.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < .5:
        image, mask, coordinates = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM), coordinates.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if random.random() < .5:
        angle = random.choice((90, 180, 270))
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
        mask = mask.rotate(angle, resample=Image.Resampling.NEAREST)
        coordinates = coordinates.rotate(angle, resample=Image.Resampling.NEAREST)
    return image, mask, coordinates


def strong_photometric(image: Image.Image) -> Image.Image:
    # 保留约 25% clean/mild 视图，让随机初始化的解码头先学会语义；其余样本继续承担域泛化增强。
    if random.random() < .25:
        return weak_photometric(image)
    if random.random() < .80:
        image = ImageEnhance.Color(image).enhance(random.uniform(.70, 1.35))
    if random.random() < .80:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(.75, 1.25))
    if random.random() < .80:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(.75, 1.30))
    if random.random() < .45:
        a = np.asarray(image, dtype=np.float32)/255
        gamma = random.uniform(.75, 1.35)
        image = Image.fromarray(np.clip(a**gamma*255, 0, 255).astype(np.uint8))
    if random.random() < .30:
        hsv = np.asarray(image.convert("HSV"), dtype=np.uint8).copy()
        hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16)+random.randint(-12, 12)) % 256
        image = Image.fromarray(hsv, mode="HSV").convert("RGB")
    if random.random() < .18:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(.2, 1.2)))
    if random.random() < .20:
        a = np.asarray(image, dtype=np.float32)
        a += np.random.normal(0, random.uniform(1.5, 5.0), a.shape)
        image = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return image


def weak_photometric(image: Image.Image) -> Image.Image:
    if random.random() < .5:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(.96, 1.04))
    if random.random() < .5:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(.96, 1.04))
    return image


def normalize_image(image: Image.Image) -> torch.Tensor:
    a = np.asarray(image, dtype=np.float32)/255
    a = (a-np.asarray(IMAGENET_MEAN, np.float32))/np.asarray(IMAGENET_STD, np.float32)
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


class SegmentationDataset(Dataset):
    def __init__(self, records: Sequence[SampleRecord], crop_weights: np.ndarray, training: bool):
        self.records, self.crop_weights, self.training = list(records), crop_weights, training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.image_path) as f:
            image = f.convert("RGB")
        with Image.open(record.mask_path) as f:
            mask = map_mask_to_internal(f.convert("L"))
        coordinates = base_coordinate_map(image.width, image.height)
        if self.training:
            image, mask, coordinates = shared_geometry(image, mask, coordinates, self.crop_weights)
            strong, weak = strong_photometric(image.copy()), weak_photometric(image.copy())
        else:
            strong = weak = image
            coordinates = Image.fromarray(np.zeros((1, 1), dtype=np.int32), mode="I")
        target = torch.from_numpy(np.ascontiguousarray(np.asarray(mask, dtype=np.uint8).astype(np.int64)))
        coord = torch.from_numpy(np.array(coordinates, dtype=np.int32, copy=True))
        strong_tensor=normalize_image(strong)
        weak_tensor=normalize_image(weak) if self.training else strong_tensor
        return strong_tensor, weak_tensor, target, record.is_pseudo, record.real_index, coord


class TestDataset(Dataset):
    def __init__(self, paths: Sequence[Path]):
        self.paths = list(paths)
    def __len__(self): return len(self.paths)
    def __getitem__(self, index):
        with Image.open(self.paths[index]) as f: image = f.convert("RGB")
        return normalize_image(image), self.paths[index].name


class CoverageRareSampler(Sampler[int]):
    """每轮先覆盖大部分唯一图片，再用少量加权抽样补充稀有类，避免全 replacement 丢掉约四成数据。"""
    def __init__(self, weights: Sequence[float], pseudo_flags: Sequence[bool], seed: int):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.pseudo_flags = torch.as_tensor(pseudo_flags, dtype=torch.bool)
        self.seed, self.epoch = int(seed), 0

    def __len__(self):
        return len(self.weights)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        count = len(self.weights)
        real_indices = torch.nonzero(~self.pseudo_flags, as_tuple=True)[0]
        pseudo_indices = torch.nonzero(self.pseudo_flags, as_tuple=True)[0]
        pseudo_count = 0
        if len(pseudo_indices):
            fraction = float(self.weights[pseudo_indices].sum() / self.weights.sum().clamp_min(1e-12))
            pseudo_count = min(count, max(1, int(round(count * fraction))))
        real_count = count - pseudo_count
        unique_count = min(real_count, len(real_indices), max(1, int(round(len(real_indices) * RCS_UNIQUE_COVERAGE))))
        unique = real_indices[torch.randperm(len(real_indices), generator=generator)[:unique_count]]
        real_extra_count = real_count - unique_count
        if real_extra_count:
            probabilities = self.weights[real_indices]
            real_extra = real_indices[torch.multinomial(probabilities, real_extra_count, replacement=True, generator=generator)]
        else:
            real_extra = torch.empty(0, dtype=torch.long)
        if pseudo_count:
            probabilities = self.weights[pseudo_indices]
            pseudo_extra = pseudo_indices[torch.multinomial(probabilities, pseudo_count, replacement=True, generator=generator)]
        else:
            pseudo_extra = torch.empty(0, dtype=torch.long)
        indices = torch.cat([unique, real_extra, pseudo_extra])
        indices = indices[torch.randperm(len(indices), generator=generator)]
        return iter(indices.tolist())


def make_loader(records, crop_weights, training, sample_weights=None, seed_offset=0, batch_size=None, workers=None):
    dataset = SegmentationDataset(records, crop_weights, training)
    worker_count=NUM_WORKERS if workers is None else workers
    common = dict(num_workers=worker_count, pin_memory=True, worker_init_fn=seed_worker, persistent_workers=worker_count>0)
    if training:
        if sample_weights is None:
            sample_weights = np.ones(len(records), dtype=np.float64)
        sampler = CoverageRareSampler(sample_weights, [record.is_pseudo for record in records], SEED + seed_offset)
        return DataLoader(dataset, batch_size=batch_size or BATCH_SIZE, sampler=sampler, drop_last=False, **common)
    return DataLoader(dataset, batch_size=batch_size or 1, shuffle=False, drop_last=False, **common)


def make_test_loader(paths, workers=None):
    worker_count=EVAL_WORKERS if workers is None else workers
    return DataLoader(TestDataset(paths), batch_size=1, shuffle=False, num_workers=worker_count, pin_memory=True, worker_init_fn=seed_worker,persistent_workers=worker_count>0)


class DinoPyramidBackbone(nn.Module):
    """DINOv2 中间层构建规范 top-down FPN；低权重 spatial stem 只补充高分辨率边界。"""
    channels = [256, 256, 256, 256]
    out_features = ["stage1", "stage2", "stage3", "stage4"]

    def __init__(self, spec: VariantSpec):
        super().__init__()
        self.spec = spec
        config = Dinov2Config.from_pretrained(spec.model_id)
        config.out_features = [f"stage{i}" for i in spec.out_indices]
        print(f"加载公开学术预训练权重：{spec.model_id}")
        self.dino = Dinov2Backbone.from_pretrained(spec.model_id, config=config)
        if USE_GRADIENT_CHECKPOINTING and hasattr(self.dino, "gradient_checkpointing_enable"):
            self.dino.gradient_checkpointing_enable()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        for layer in self.dino.encoder.layer[spec.train_from_layer:]:
            for p in layer.parameters(): p.requires_grad_(True)
        if hasattr(self.dino, "layernorm"):
            for p in self.dino.layernorm.parameters(): p.requires_grad_(True)
        self.lateral_projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(spec.hidden_size, 256, 1, bias=False), nn.GroupNorm(32, 256), nn.GELU())
            for _ in range(4)
        ])
        self.output_blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.GroupNorm(32, 256), nn.GELU())
            for _ in range(4)
        ])
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1, bias=False), nn.GroupNorm(16, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.GroupNorm(32, 128), nn.GELU(),
            nn.Conv2d(128, 256, 3, 1, 1, bias=False), nn.GroupNorm(32, 256), nn.GELU(),
        )
        # 初始仅让随机 spatial stem 贡献 10%，避免它淹没 ImageNet 预训练 DINO 特征。
        self.stem_gate_logit = nn.Parameter(torch.tensor(-1.0986123))

    def forward(self, pixel_values: torch.Tensor) -> BackboneOutput:
        h, w = pixel_values.shape[-2:]
        pad_h, pad_w = (-h) % 14, (-w) % 14
        dino_input = F.pad(pixel_values, (0, pad_w, 0, pad_h), mode="replicate")
        features = self.dino(dino_input).feature_maps
        sizes = [(math.ceil(h/4), math.ceil(w/4)), (math.ceil(h/8), math.ceil(w/8)),
                 (math.ceil(h/16), math.ceil(w/16)), (math.ceil(h/32), math.ceil(w/32))]
        lateral = [
            F.interpolate(projection(feature), size=size, mode="bilinear", align_corners=False)
            for projection, feature, size in zip(self.lateral_projections, features, sizes)
        ]
        f32 = self.output_blocks[3](lateral[3])
        f16 = self.output_blocks[2](lateral[2] + F.interpolate(f32, size=sizes[2], mode="bilinear", align_corners=False))
        f8 = self.output_blocks[1](lateral[1] + F.interpolate(f16, size=sizes[1], mode="bilinear", align_corners=False))
        spatial_detail = self.stem(pixel_values)
        stem_gate = 0.40 * torch.sigmoid(self.stem_gate_logit)
        f4 = self.output_blocks[0](lateral[0] + F.interpolate(f8, size=sizes[0], mode="bilinear", align_corners=False) + stem_gate * spatial_detail)
        return BackboneOutput(feature_maps=(f4, f8, f16, f32))


@dataclass
class HybridSegmentationOutput:
    core_outputs: object
    dense_logits: torch.Tensor
    query_fusion: torch.Tensor

    @property
    def class_queries_logits(self): return self.core_outputs.class_queries_logits
    @property
    def masks_queries_logits(self): return self.core_outputs.masks_queries_logits
    @property
    def auxiliary_logits(self): return self.core_outputs.auxiliary_logits
    @property
    def pixel_decoder_last_hidden_state(self): return self.core_outputs.pixel_decoder_last_hidden_state


class DinoMask2Former(nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        self.spec = VARIANTS[variant]
        dummy = Dinov2Config(hidden_size=256, num_hidden_layers=4, num_attention_heads=8, out_features=["stage1", "stage2", "stage3", "stage4"])
        config = Mask2FormerConfig(
            backbone_config=dummy, num_labels=NUM_CLASSES, feature_strides=[4, 8, 16, 32],
            feature_size=128, mask_feature_size=128, hidden_dim=256,
            encoder_layers=3, decoder_layers=6, num_attention_heads=8,
            encoder_feedforward_dim=512, dim_feedforward=1024, num_queries=80,
            train_num_points=4096, class_weight=1.0, mask_weight=1.0, dice_weight=1.0,
            ignore_value=INTERNAL_IGNORE_ID, use_auxiliary_loss=True,
            id2label={i: name for i, name in enumerate(CLASS_NAMES)},
            label2id={name: i for i, name in enumerate(CLASS_NAMES)},
        )
        self.core = Mask2FormerForUniversalSegmentation(config)
        self.core.model.pixel_level_module.encoder = DinoPyramidBackbone(self.spec)
        # 该版本把 input_projections 保存在普通 Python list 中，Module.to() 不会递归处理。
        for index, projection in enumerate(self.core.model.transformer_module.input_projections):
            # 同时注册为子模块，否则这个 transformers 版本的普通 list 不会随模型迁移到 CUDA，
            # 也不会进入 optimizer/checkpoint。
            self.core.model.transformer_module.add_module(f"registered_input_projection_{index}", projection)
        self.dense_head = nn.Sequential(
            nn.Conv2d(128, 128, 3, 1, 1, bias=False), nn.GroupNorm(16, 128), nn.GELU(),
            nn.Dropout2d(0.10), nn.Conv2d(128, NUM_CLASSES, 1),
        )
        initial_ratio = QUERY_FUSION_INITIAL / QUERY_FUSION_MAX
        self.query_fusion_logit = nn.Parameter(torch.full((NUM_CLASSES,), math.log(initial_ratio / (1.0 - initial_ratio))))
        # 所有可训练参数保留 FP32 master weights；BF16 只由 autocast 临时用于算子，
        # 避免 AdamW 直接更新 BF16 解码器/分类器权重造成精度与收敛损失。

    @property
    def pyramid(self) -> DinoPyramidBackbone:
        return self.core.model.pixel_level_module.encoder

    def forward(self, images, mask_labels=None, class_labels=None):
        # transformers 5.15 在关闭 auxiliary loss 时仍从 intermediate states 取最终查询；
        # 显式请求 hidden states，但不把辅助 logits 暴露或计入外部损失。
        # autocast 封装在模型边界，避免训练/验证/伪标签不同调用路径出现 FP32/BF16
        # projection 类型不一致。
        with torch.amp.autocast(
            device_type=images.device.type,
            dtype=torch.bfloat16,
            enabled=images.device.type == "cuda" and USE_AMP,
        ):
            outputs = self.core(
                pixel_values=images,
                mask_labels=mask_labels,
                class_labels=class_labels,
                output_hidden_states=True,
                output_auxiliary_logits=True,
            )
            dense_logits = self.dense_head(outputs.pixel_decoder_last_hidden_state)
            query_fusion = QUERY_FUSION_MAX * torch.sigmoid(self.query_fusion_logit)
            return HybridSegmentationOutput(outputs, dense_logits, query_fusion)


def make_query_targets(targets: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    mask_labels, class_labels = [], []
    for target in targets:
        classes = torch.unique(target[target != INTERNAL_IGNORE_ID])
        mask_labels.append(torch.stack([(target == c).float() for c in classes]) if len(classes) else torch.zeros((0, *target.shape), device=target.device))
        class_labels.append(classes.long())
    return mask_labels, class_labels


def query_semantic_logits(outputs: HybridSegmentationOutput, size: tuple[int, int]) -> torch.Tensor:
    class_probability = torch.softmax(outputs.class_queries_logits.float(), dim=-1)[..., :-1]
    masks = F.interpolate(outputs.masks_queries_logits.float(), size=size, mode="bilinear", align_corners=False)
    masks = torch.sigmoid(masks)
    scores = torch.einsum("bqc,bqhw->bchw", class_probability, masks)
    scores = scores / scores.sum(1, keepdim=True).clamp_min(1e-6)
    return torch.log(scores.clamp_min(1e-6))


def semantic_logits(outputs: HybridSegmentationOutput, size: tuple[int, int]) -> torch.Tensor:
    """Dense 主预测与同一模型 query 预测做受限可学习融合；不是多模型 ensemble。"""
    dense = F.interpolate(outputs.dense_logits.float(), size=size, mode="bilinear", align_corners=False)
    dense_probability = torch.softmax(dense, 1)
    query_probability = torch.softmax(query_semantic_logits(outputs, size), 1)
    gate = outputs.query_fusion.float().view(1, NUM_CLASSES, 1, 1)
    probability = (1.0 - gate) * dense_probability + gate * query_probability
    probability = probability / probability.sum(1, keepdim=True).clamp_min(1e-6)
    return torch.log(probability.clamp_min(1e-6))


def lovasz_gradient(gt_sorted: torch.Tensor) -> torch.Tensor:
    intersection = gt_sorted.sum() - gt_sorted.float().cumsum(0)
    union = gt_sorted.sum() + (1-gt_sorted).float().cumsum(0)
    jaccard = 1-intersection/union.clamp_min(1e-12)
    if len(jaccard)>1: jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits.float(), 1).permute(0,2,3,1).reshape(-1, NUM_CLASSES)
    labels = labels.reshape(-1); valid = labels != INTERNAL_IGNORE_ID
    probabilities, labels = probabilities[valid], labels[valid]
    if labels.numel()==0: return logits.sum()*0
    losses=[]
    for c in range(NUM_CLASSES):
        foreground=(labels==c).float()
        if foreground.sum()==0: continue
        errors=(foreground-probabilities[:,c]).abs(); sorted_errors, order=torch.sort(errors,descending=True)
        losses.append(torch.dot(sorted_errors,lovasz_gradient(foreground[order])))
    return torch.stack(losses).mean() if losses else logits.sum()*0


class TrainingLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        self.register_buffer("weights", class_weights)

    def forward(self, model: DinoMask2Former, images: torch.Tensor, targets: torch.Tensor, include_query_loss: bool):
        mask_labels, class_labels = make_query_targets(targets) if include_query_loss else (None, None)
        outputs = model(images)
        dense = semantic_logits(outputs, targets.shape[-2:])
        ce = F.cross_entropy(dense, targets, weight=self.weights, ignore_index=INTERNAL_IGNORE_ID)
        lovasz = lovasz_softmax_loss(dense, targets)
        if include_query_loss:
            auxiliary = [
                {"masks_queries_logits": item["masks_queries_logits"].float(),
                 "class_queries_logits": item["class_queries_logits"].float()}
                for item in (outputs.auxiliary_logits or [])
            ]
            query_dict = model.core.get_loss_dict(
                outputs.masks_queries_logits.float(), outputs.class_queries_logits.float(),
                mask_labels, class_labels, auxiliary,
            )
            # Deep supervision 对各 decoder 层取均值，再用很小外部系数；旧实现的 raw query
            # 虽写作 0.20，实测却占总 loss 约 65%，会压制语义 CE/Lovasz。
            query = model.core.get_loss(query_dict) / max(1, 1 + len(auxiliary))
        else:query=dense.sum()*0
        return CE_RATIO*ce + LOVASZ_RATIO*lovasz + MASK2FORMER_RATIO*query, dense, outputs


class ConflictMemory:
    def __init__(self, image_count: int):
        self.streak = np.zeros((image_count, NOISE_GRID*NOISE_GRID), dtype=np.uint8)
        self.last_epoch = np.zeros_like(self.streak, dtype=np.uint8)

    @torch.no_grad()
    def suppress(self, labels, logits, flip_logits, coordinates, indices, epoch):
        probs=torch.softmax(logits.float(),1); conf,pred=probs.max(1)
        flip_pred=torch.softmax(flip_logits.float(),1).argmax(1)
        conflict=(labels!=INTERNAL_IGNORE_ID)&(pred!=labels)&(pred==flip_pred)&(conf>=NOISE_CONFIDENCE)
        filtered=labels.clone(); suppressed=0; valid=int((labels!=INTERNAL_IGNORE_ID).sum())
        small_conf=F.interpolate(conflict[:,None].float(),(NOISE_UPDATE_SIZE,NOISE_UPDATE_SIZE),mode="nearest")[:,0].bool()
        small_coord=F.interpolate(coordinates[:,None].float(),(NOISE_UPDATE_SIZE,NOISE_UPDATE_SIZE),mode="nearest")[:,0].long()
        for b in range(len(labels)):
            index=int(indices[b])
            if index<0: continue
            coords=small_coord[b].ravel().cpu().numpy(); values=small_conf[b].ravel().cpu().numpy().astype(np.float32)
            observed=np.bincount(coords,minlength=NOISE_GRID**2); sums=np.bincount(coords,weights=values,minlength=NOISE_GRID**2)
            cells=np.flatnonzero(observed>0); stable=sums[cells]/observed[cells]>=.90
            previous=self.last_epoch[index,cells]==epoch-1
            self.streak[index,cells]=np.where(stable,np.where(previous,np.minimum(self.streak[index,cells]+1,255),1),0).astype(np.uint8)
            self.last_epoch[index,cells]=np.uint8(epoch)
            full=coordinates[b].long().clamp(0,NOISE_GRID**2-1)
            persistent=torch.from_numpy(self.streak[index]).to(labels.device)[full]>=NOISE_REQUIRED_EPOCHS
            mask=conflict[b]&persistent; filtered[b][mask]=INTERNAL_IGNORE_ID; suppressed+=int(mask.sum())
        return filtered,suppressed,valid


def model_parameter_groups(model: DinoMask2Former):
    groups={}
    last=model.spec.layers-1
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        match=re.search(r"encoder\.dino\.encoder\.layer\.(\d+)",name)
        if match:
            layer=int(match.group(1)); lr=BACKBONE_LR*(LAYERWISE_LR_DECAY**(last-layer)); tag=f"dino_{layer}"
        elif "encoder.dino" in name:
            lr=BACKBONE_LR*(LAYERWISE_LR_DECAY**4); tag="dino_other"
        else:
            lr=HEAD_LR; tag="head"
        lower = name.lower()
        decay=0.0 if p.ndim <= 1 or name.endswith("bias") or "norm" in lower or "embed" in lower else WEIGHT_DECAY
        groups.setdefault((tag,lr,decay),[]).append(p)
    return [dict(params=params,lr=lr,weight_decay=decay,name=tag) for (tag,lr,decay),params in groups.items()]


def architecture_learning_gate(
    model: DinoMask2Former,
    image_paths: Sequence[Path],
    mask_paths: Sequence[Path],
    per_image_counts: np.ndarray,
    crop_weights: np.ndarray,
    class_weights: np.ndarray,
    device: torch.device,
    steps: int = 40,
) -> dict:
    """正式长训前验证结构确实能学会一个 class-rich crop；不通过就直接停止。"""
    presence = (per_image_counts > 0).sum(1)
    candidate = int(np.argmax(presence * 1_000_000 + per_image_counts[:, 7]))
    record = SampleRecord(image_paths[candidate], mask_paths[candidate], False, candidate)
    loader = make_loader([record], crop_weights, True, np.ones(1), seed_offset=919, batch_size=1, workers=0)
    strong, _, target, _, _, _ = next(iter(loader))
    strong, target = strong.to(device), target.to(device)
    criterion = TrainingLoss(torch.as_tensor(class_weights, device=device))
    optimizer = torch.optim.AdamW(model_parameter_groups(model))

    def metrics(logits):
        confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)
        update_confusion(confusion, target, logits.argmax(1))
        return calculate_iou(confusion.cpu())

    model.train()
    gradient_groups = {"dino": [], "fpn": [], "pixel_decoder": [], "query_decoder": [], "dense_head": [], "class_predictor": []}
    initial_loss = initial_miou = None
    final_loss = final_miou = None
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=USE_AMP and device.type == "cuda"):
            loss, logits, _ = criterion(model, strong, target, True)
        if step == 1:
            initial_loss, (initial_miou, _) = float(loss.detach()), metrics(logits.detach())
        loss.backward()
        if step == 1:
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                if "encoder.dino.encoder.layer" in name: key = "dino"
                elif "pixel_level_module.encoder" in name: key = "fpn"
                elif "pixel_level_module.decoder" in name: key = "pixel_decoder"
                elif "dense_head" in name: key = "dense_head"
                elif "class_predictor" in name: key = "class_predictor"
                else: key = "query_decoder"
                gradient_groups[key].append(float(parameter.grad.float().norm()))
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        if step == steps:
            final_loss, (final_miou, final_iou) = float(loss.detach()), metrics(logits.detach())
    gradient_summary = {key: float(np.mean(values)) if values else 0.0 for key, values in gradient_groups.items()}
    trainable_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    passed = (
        math.isfinite(final_loss) and final_loss < initial_loss * 0.60 and final_miou >= 0.65
        and all(value > 0 and math.isfinite(value) for value in gradient_summary.values())
        and trainable_dtypes == ["torch.float32"]
    )
    report = {
        "run_signature": RUN_SIGNATURE, "variant": model.spec.name, "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sample": image_paths[candidate].name, "steps": steps, "initial_loss": initial_loss,
        "final_loss": final_loss, "initial_mIoU": initial_miou, "final_mIoU": final_miou,
        "final_class_iou": {str(k): (v if math.isfinite(v) else None) for k, v in final_iou.items()},
        "gradient_norm_mean": gradient_summary, "trainable_dtypes": trainable_dtypes, "passed": passed,
    }
    atomic_json_save(report, RESULTS_DIR / "architecture_learning_gate.json")
    print(f"架构学习门禁：loss {initial_loss:.4f}->{final_loss:.4f}，crop mIoU {initial_miou:.4f}->{final_miou:.4f}，FP32={trainable_dtypes == ['torch.float32']}")
    if not passed:
        raise RuntimeError("架构学习门禁未通过，已在正式24轮训练前停止。请查看 architecture_learning_gate.json。")
    return report


@torch.no_grad()
def update_ema(teacher: nn.Module, student: nn.Module, decay: float):
    teacher_state, student_state=teacher.state_dict(),student.state_dict()
    for key,t in teacher_state.items():
        s=student_state[key].detach()
        if t.dtype.is_floating_point: t.mul_(decay).add_(s.to(t.dtype),alpha=1-decay)
        else: t.copy_(s)


def update_confusion(confusion, labels, predictions):
    labels,predictions=labels.ravel(),predictions.ravel();valid=labels!=INTERNAL_IGNORE_ID
    confusion += torch.bincount(labels[valid]*NUM_CLASSES+predictions[valid],minlength=NUM_CLASSES**2).reshape(NUM_CLASSES,NUM_CLASSES)


def calculate_iou(confusion):
    c=confusion.double();inter=torch.diag(c);union=c.sum(0)+c.sum(1)-inter
    values=[float(inter[i]/union[i]) if union[i]>0 else math.nan for i in range(NUM_CLASSES)]
    return float(np.nanmean(values)),{i:v for i,v in enumerate(values)}


def tile_positions(length: int, tile: int, overlap: int) -> list[int]:
    if length<=tile:return [0]
    stride=tile-overlap; positions=list(range(0,length-tile+1,stride))
    if positions[-1]!=length-tile:positions.append(length-tile)
    return positions


@torch.inference_mode()
def predict_sliding_logits(model: DinoMask2Former, image: torch.Tensor, device: torch.device, allow_direct: bool = False) -> torch.Tensor:
    _,_,h,w=image.shape; ys,xs=tile_positions(h,TILE_SIZE,TILE_OVERLAP),tile_positions(w,TILE_SIZE,TILE_OVERLAP)
    if allow_direct and max(h,w)<=DIRECT_INFERENCE_MAX_SIDE:
        try:
            return semantic_logits(model(image),(h,w))
        except torch.cuda.OutOfMemoryError:
            print(f"警告：{h}x{w} 整图推理显存不足，自动回退 768 overlap sliding-window。")
            gc.collect();torch.cuda.empty_cache()
    output=torch.zeros((1,NUM_CLASSES,h,w),device=device);weight=torch.zeros((1,1,h,w),device=device)
    window=torch.outer(torch.hann_window(TILE_SIZE,periodic=False,device=device),torch.hann_window(TILE_SIZE,periodic=False,device=device)).clamp_min(.05)[None,None]
    for y in ys:
        for x in xs:
            patch=image[:,:,y:min(y+TILE_SIZE,h),x:min(x+TILE_SIZE,w)];ph,pw=patch.shape[-2:]
            if ph<TILE_SIZE or pw<TILE_SIZE: patch=F.pad(patch,(0,TILE_SIZE-pw,0,TILE_SIZE-ph),mode="replicate")
            outputs=model(patch);logits=semantic_logits(outputs,(TILE_SIZE,TILE_SIZE))[:,:,:ph,:pw]
            output[:,:,y:y+ph,x:x+pw]+=logits*window[:,:,:ph,:pw];weight[:,:,y:y+ph,x:x+pw]+=window[:,:,:ph,:pw]
    return output/weight.clamp_min(1e-6)


@torch.inference_mode()
def validate(model, loader, device, description):
    model.eval();confusion=torch.zeros((NUM_CLASSES,NUM_CLASSES),dtype=torch.int64,device=device);loss_sum=torch.zeros((),dtype=torch.float64,device=device);count=0
    for strong,_,targets,_,_,_ in tqdm(loader,desc=description,leave=False,dynamic_ncols=True):
        strong,targets=strong.to(device,non_blocking=True),targets.to(device,non_blocking=True)
        with torch.amp.autocast(device_type=device.type,dtype=amp_dtype(device),enabled=USE_AMP and device.type=="cuda"):
            logits=predict_sliding_logits(model,strong,device)
            loss_logits=F.interpolate(logits,size=(VALIDATION_LOSS_SIZE,VALIDATION_LOSS_SIZE),mode="bilinear",align_corners=False)
            loss_targets=F.interpolate(targets[:,None].float(),size=(VALIDATION_LOSS_SIZE,VALIDATION_LOSS_SIZE),mode="nearest")[:,0].long()
            loss=F.cross_entropy(loss_logits,loss_targets,ignore_index=INTERNAL_IGNORE_ID)+.25*lovasz_softmax_loss(loss_logits,loss_targets)
        update_confusion(confusion,targets,logits.argmax(1));loss_sum+=loss.detach().double();count+=1
    miou,ious=calculate_iou(confusion.cpu());return float(loss_sum)/max(count,1),miou,ious


def selection_score(domain_miou,random_miou,domain_iou):
    priority=np.nanmean([domain_iou[c] for c in PRIORITY_CLASS_IDS])
    return .70*domain_miou+.20*random_miou+.10*priority


def checkpoint_state(model,epoch,stage,domain_miou,random_miou,domain_iou,random_iou,score,source="EMA"):
    return {"model_state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"epoch":epoch,"stage":stage,"checkpoint_source":source,"run_signature":RUN_SIGNATURE,"variant":model.spec.name,"pretrained_model":model.spec.model_id,"domain_mIoU":domain_miou,"random_mIoU":random_miou,"domain_class_iou":domain_iou,"random_class_iou":random_iou,"selection_score":score,"num_classes":NUM_CLASSES,"ignore_index":INTERNAL_IGNORE_ID,"label_mapping":"0->255; 1-8->0-7","seed":SEED}


def load_checkpoint(model,path,device):
    checkpoint=torch.load(path,map_location=device,weights_only=False);model.load_state_dict(checkpoint["model_state_dict"],strict=True);return checkpoint


def save_history(history,prefix):
    fields=list(history[0])
    with (RESULTS_DIR/f"{prefix}_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(history)
    epochs=[int(r["epoch"]) for r in history]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2));axes[0].plot(epochs,[float(r["train_loss"]) for r in history],label="train");axes[0].plot(epochs,[float(r["domain_val_loss"]) for r in history],label="domain-val");axes[0].legend();axes[0].grid(alpha=.25);axes[1].plot(epochs,[float(r["domain_val_mIoU"]) for r in history],label="domain-val");axes[1].plot(epochs,[float(r["random_val_mIoU"]) for r in history],label="random-val");axes[1].legend();axes[1].grid(alpha=.25);fig.tight_layout();fig.savefig(RESULTS_DIR/f"{prefix}_curves.png",dpi=160);plt.close(fig)


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }



def restore_rng_state(state: dict | None) -> None:
    if not state:
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])

    torch_state = state.get("torch")
    if torch_state is not None:
        if not torch.is_tensor(torch_state):
            torch_state = torch.as_tensor(torch_state, dtype=torch.uint8)
        torch.set_rng_state(
            torch_state.detach().cpu().to(dtype=torch.uint8)
        )

    cuda_states = state.get("cuda")
    if cuda_states is not None and torch.cuda.is_available():
        cuda_states = [
            s.detach().cpu().to(dtype=torch.uint8)
            if torch.is_tensor(s)
            else torch.as_tensor(s, dtype=torch.uint8)
            for s in cuda_states
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def compact_resume_state(model,parameter_names):
    """冻结的 DINOv2 前层可由公开预训练权重重建，不在每个断点里重复存两份。"""
    state=model.state_dict();keys=set(parameter_names)|{name for name,_ in model.named_buffers()}
    return {name:value for name,value in state.items() if name in keys}


def load_compact_resume_state(model,state):
    result=model.load_state_dict(state,strict=False)
    if result.unexpected_keys:raise RuntimeError(f"断点包含未知模型参数：{result.unexpected_keys[:5]}")


def save_training_resume(student,teacher,optimizer,scheduler,scaler,stage_key,epoch,epochs,best_score,patience,history,last_metrics,ema_updates,noise_memory,completed,resume_path=RESUME_CHECKPOINT_PATH):
    parameter_names=[name for name,p in student.named_parameters() if p.requires_grad]
    payload={
        "run_signature":RUN_SIGNATURE,"stage_key":stage_key,"epoch":epoch,"total_epochs":epochs,"completed":completed,
        "resume_parameter_names":parameter_names,"student_state_dict":compact_resume_state(student,parameter_names),"teacher_state_dict":compact_resume_state(teacher,parameter_names),"optimizer_state_dict":optimizer.state_dict(),
        "scheduler_state_dict":scheduler.state_dict(),"scaler_state_dict":scaler.state_dict(),"best_score":best_score,"patience":patience,
        "history":history,"last_metrics":last_metrics,"ema_updates":ema_updates,"ema_schedule_version":EMA_SCHEDULE_VERSION,"rng_state":capture_rng_state(),
        "noise_streak":noise_memory.streak if noise_memory is not None else None,
        "noise_last_epoch":noise_memory.last_epoch if noise_memory is not None else None,
        "saved_at":time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_torch_save(payload,resume_path)


def train_stage(student,teacher,train_loader,domain_loader,random_loader,class_weights,device,stage,prefix,epochs,checkpoint_path,pseudo_range=(0,0),noise_memory=None,initial_best=None):
    criterion=TrainingLoss(torch.as_tensor(class_weights,device=device));optimizer=torch.optim.AdamW(model_parameter_groups(student));updates=math.ceil(len(train_loader)/GRADIENT_ACCUMULATION)*epochs
    warmup_updates = min(LR_WARMUP_UPDATES, max(1, updates // 10))
    def lr_multiplier(step):
        if step < warmup_updates:
            return max((step + 1) / warmup_updates, 1e-3)
        progress = (step - warmup_updates) / max(updates - warmup_updates, 1)
        return max((1 - min(progress, 1.0)) ** POLY_POWER, 1e-3)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_multiplier)
    scaler=torch.amp.GradScaler(device.type,enabled=USE_AMP and device.type=="cuda" and amp_dtype(device)==torch.float16)
    best_score=-float("inf");patience=0;history=[];times=[];start_epoch=1;last_metrics=None;ema_updates=0;teacher_was_reset=False;resume_epoch=0
    if initial_best is not None:
        dmiou,rmiou,diou,riou=initial_best;best_score=selection_score(dmiou,rmiou,diou);last_metrics={"dloss":float("nan"),"rloss":float("nan"),"dmiou":dmiou,"rmiou":rmiou,"diou":diou,"riou":riou,"score":best_score};atomic_torch_save(checkpoint_state(teacher,0,stage,dmiou,rmiou,diou,riou,best_score),checkpoint_path)
    if RESUME_CHECKPOINT_PATH.is_file():
        resume=torch.load(RESUME_CHECKPOINT_PATH,map_location="cpu",weights_only=False)
        if resume.get("run_signature")!=RUN_SIGNATURE:
            raise RuntimeError("training_resume.pth 与当前电脑适配配置不兼容，已停止以避免错误续训。")
        if resume.get("stage_key")==prefix:
            load_compact_resume_state(student,resume["student_state_dict"]);load_compact_resume_state(teacher,resume["teacher_state_dict"])
            optimizer.load_state_dict(resume["optimizer_state_dict"]);scheduler.load_state_dict(resume["scheduler_state_dict"]);scaler.load_state_dict(resume["scaler_state_dict"])
            best_score=float(resume["best_score"]);patience=int(resume["patience"]);history=list(resume.get("history",[]));last_metrics=resume.get("last_metrics");resume_epoch=int(resume["epoch"]);start_epoch=resume_epoch+1
            if noise_memory is not None and resume.get("noise_streak") is not None:
                noise_memory.streak=resume["noise_streak"];noise_memory.last_epoch=resume["noise_last_epoch"]
            ema_updates=int(resume.get("ema_updates",scheduler.last_epoch))
            if resume.get("ema_schedule_version")!=EMA_SCHEDULE_VERSION:
                teacher.load_state_dict(student.state_dict(),strict=True);ema_updates=0;teacher_was_reset=True;print(f"[{stage}] 旧断点使用固定EMA=0.999；已从第 {resume['epoch']} 轮 Student 重置 Teacher，并启用EMA warm-up。")
            restore_rng_state(resume.get("rng_state"))
            if resume.get("completed") and int(resume["epoch"])>=epochs:
                print(f"[{stage}] 检测到该阶段已完成，直接使用最佳权重。")
                return torch.load(checkpoint_path,map_location="cpu",weights_only=False)
            if resume.get("completed"):
                print(f"[{stage}] 旧断点曾被 Early Stopping 提前结束；现恢复完整轮数，从 epoch {start_epoch} 继续。")
            print(f"[{stage}] 已恢复 epoch {resume['epoch']}/{epochs}，将从 epoch {start_epoch} 继续。")
        else:
            print(f"[{stage}] 当前断点属于 {resume.get('stage_key')}，本阶段按 pipeline 状态处理。")
    if teacher_was_reset:
        print(f"[{stage}] 先对恢复后的第 {resume_epoch} 轮 Student 做完整双验证；此步骤不训练。")
        dloss,dmiou,diou=validate(teacher,domain_loader,device,f"{stage} 恢复核验 domain-val");rloss,rmiou,riou=validate(teacher,random_loader,device,f"{stage} 恢复核验 random-val");score=selection_score(dmiou,rmiou,diou)
        if score>best_score+EARLY_STOPPING_MIN_DELTA:
            best_score=score;patience=0;atomic_torch_save(checkpoint_state(teacher,resume_epoch,stage,dmiou,rmiou,diou,riou,score),checkpoint_path)
        last_metrics={"dloss":dloss,"rloss":rloss,"dmiou":dmiou,"rmiou":rmiou,"diou":diou,"riou":riou,"score":score}
        with (RESULTS_DIR/f"{prefix}_resume_recovery_validation.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["checkpoint_epoch","domain_val_loss","random_val_loss","domain_val_mIoU","random_val_mIoU","selection_score",*[f"Domain_IoU_{c+1}_{name}" for c,name in enumerate(CLASS_NAMES)],*[f"Random_IoU_{c+1}_{name}" for c,name in enumerate(CLASS_NAMES)]]);w.writerow([resume_epoch,f"{dloss:.8f}",f"{rloss:.8f}",f"{dmiou:.8f}",f"{rmiou:.8f}",f"{score:.8f}",*[f"{diou[c]:.8f}" for c in range(NUM_CLASSES)],*[f"{riou[c]:.8f}" for c in range(NUM_CLASSES)]])
        print(f"[{stage}] 恢复核验 | random {rmiou:.4f} | domain {dmiou:.4f} | score {score:.4f} | IoU "+" ".join(f"{c+1}:{diou[c]:.3f}" for c in range(NUM_CLASSES)))
        if rmiou<.55 or dmiou<.30:print("严重警告：恢复后的 Student 完整验证仍明显偏低。脚本会继续监督训练，但不会在低质量监督模型上提前生成伪标签。")
    for epoch in range(start_epoch,epochs+1):
        started=time.time();student.train();teacher.eval();optimizer.zero_grad(set_to_none=True);running=batches=0;pseudo_ok=pseudo_all=noise_ignored=noise_valid=0
        fraction=(epoch-1)/max(epochs-1,1);pseudo_weight=pseudo_range[0]+fraction*(pseudo_range[1]-pseudo_range[0])
        progress=tqdm(train_loader,desc=f"{stage} {epoch:02d}/{epochs}",leave=False,dynamic_ncols=True)
        for step,(strong,weak,targets,is_pseudo,indices,coordinates) in enumerate(progress):
            strong,weak,targets=strong.to(device,non_blocking=True),weak.to(device,non_blocking=True),targets.to(device,non_blocking=True);coordinates,indices=coordinates.to(device,non_blocking=True),indices.to(device,non_blocking=True);is_pseudo=torch.as_tensor(is_pseudo,dtype=torch.bool,device=device)
            training_targets=targets.clone();teacher_logits=None
            need_teacher=bool(is_pseudo.any()) or (noise_memory is not None and epoch>NOISE_WARMUP_EPOCHS and step%NOISE_CHECK_INTERVAL==0)
            if need_teacher:
                with torch.no_grad(),torch.amp.autocast(device_type=device.type,dtype=amp_dtype(device),enabled=USE_AMP and device.type=="cuda"):
                    teacher_logits=semantic_logits(teacher(weak),targets.shape[-2:])
            if bool(is_pseudo.any()) and teacher_logits is not None:
                conf,pred=torch.softmax(teacher_logits.float(),1).max(1);fixed=(training_targets!=INTERNAL_IGNORE_ID)&is_pseudo[:,None,None]
                valid=fixed&(pred==training_targets)&(conf>=PSEUDO_ONLINE_CONFIDENCE);training_targets[fixed&~valid]=INTERNAL_IGNORE_ID;pseudo_ok+=int(valid.sum());pseudo_all+=int(fixed.sum())
            if noise_memory is not None and epoch>NOISE_WARMUP_EPOCHS and step%NOISE_CHECK_INTERVAL==0 and teacher_logits is not None and bool((~is_pseudo).any()):
                with torch.no_grad(),torch.amp.autocast(device_type=device.type,dtype=amp_dtype(device),enabled=USE_AMP and device.type=="cuda"):
                    flipped=torch.flip(weak[~is_pseudo],dims=[3]);flip_logits=torch.flip(semantic_logits(teacher(flipped),targets.shape[-2:]),dims=[3])
                filtered,ignored,valid_count=noise_memory.suppress(training_targets[~is_pseudo],teacher_logits[~is_pseudo],flip_logits,coordinates[~is_pseudo],indices[~is_pseudo],epoch);training_targets[~is_pseudo]=filtered;noise_ignored+=ignored;noise_valid+=valid_count
            with torch.amp.autocast(device_type=device.type,dtype=amp_dtype(device),enabled=USE_AMP and device.type=="cuda"):
                include_query=not bool(is_pseudo.any());loss,_,_=criterion(student,strong,training_targets,include_query);loss=loss*(pseudo_weight if bool(is_pseudo.all()) else 1.0)
            scaler.scale(loss/GRADIENT_ACCUMULATION).backward();update=(step+1)%GRADIENT_ACCUMULATION==0 or step+1==len(train_loader)
            if update:
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],1.0);scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);scheduler.step();ema_updates+=1;ema_decay=min(EMA_DECAY,(1+ema_updates)/(10+ema_updates));update_ema(teacher,student,ema_decay)
            running+=float(loss.detach());batches+=1
            if step%20==0 or step+1==len(train_loader):progress.set_postfix(loss=f"{running/batches:.3f}",lr=f"{optimizer.param_groups[0]['lr']:.1e}",pseudo=f"{pseudo_ok/max(pseudo_all,1):.3f}")
        validate_now=epoch%VALIDATION_INTERVAL==0 or epoch==epochs
        improved=False
        if validate_now:
            ema_dloss,ema_dmiou,ema_diou=validate(teacher,domain_loader,device,f"{stage} EMA domain-val");ema_rloss,ema_rmiou,ema_riou=validate(teacher,random_loader,device,f"{stage} EMA random-val");ema_score=selection_score(ema_dmiou,ema_rmiou,ema_diou)
            candidate_model,candidate_source=teacher,"EMA";dloss,dmiou,diou,rloss,rmiou,riou,score=ema_dloss,ema_dmiou,ema_diou,ema_rloss,ema_rmiou,ema_riou,ema_score
            student_dmiou=student_rmiou=student_score=float("nan")
            if epoch<=EMA_DIAGNOSTIC_EPOCHS:
                student_dloss,student_dmiou,student_diou=validate(student,domain_loader,device,f"{stage} Student domain-val")
                student_rloss,student_rmiou,student_riou=validate(student,random_loader,device,f"{stage} Student random-val")
                student_score=selection_score(student_dmiou,student_rmiou,student_diou)
                if student_score>ema_score:
                    candidate_model,candidate_source=student,"Student";dloss,dmiou,diou,rloss,rmiou,riou,score=student_dloss,student_dmiou,student_diou,student_rloss,student_rmiou,student_riou,student_score
                gap=student_rmiou-ema_rmiou
                print(f"[{stage}] EMA诊断 epoch {epoch}: Student random={student_rmiou:.4f}, EMA random={ema_rmiou:.4f}, gap={gap:+.4f}")
                if epoch==EMA_DIAGNOSTIC_EPOCHS and gap>EMA_MAX_ALLOWED_MIOU_GAP:
                    raise RuntimeError(f"EMA 仍异常滞后：第{epoch}轮 Student/EMA random-val 差距 {gap:.4f} > {EMA_MAX_ALLOWED_MIOU_GAP:.2f}，已停止避免浪费后续训练。")
            improved=score>best_score+EARLY_STOPPING_MIN_DELTA
            if improved:best_score=score;patience=0;atomic_torch_save(checkpoint_state(candidate_model,epoch,stage,dmiou,rmiou,diou,riou,score,candidate_source),checkpoint_path)
            else:patience+=1
            last_metrics={"dloss":dloss,"rloss":rloss,"dmiou":dmiou,"rmiou":rmiou,"diou":diou,"riou":riou,"score":score,"source":candidate_source,"ema_dmiou":ema_dmiou,"ema_rmiou":ema_rmiou,"student_dmiou":student_dmiou,"student_rmiou":student_rmiou,"student_score":student_score}
        if last_metrics is None:
            last_metrics={"dloss":float("nan"),"rloss":float("nan"),"dmiou":float("nan"),"rmiou":float("nan"),"diou":{c:float("nan") for c in range(NUM_CLASSES)},"riou":{c:float("nan") for c in range(NUM_CLASSES)},"score":float("nan"),"source":"none","ema_dmiou":float("nan"),"ema_rmiou":float("nan"),"student_dmiou":float("nan"),"student_rmiou":float("nan"),"student_score":float("nan")}
        dloss,rloss,dmiou,rmiou,diou,riou,score=(last_metrics[k] for k in ("dloss","rloss","dmiou","rmiou","diou","riou","score"))
        row={"epoch":epoch,"validated":int(validate_now),"selected_model":last_metrics.get("source","none"),"train_loss":f"{running/max(batches,1):.8f}","domain_val_loss":f"{dloss:.8f}","random_val_loss":f"{rloss:.8f}","domain_val_mIoU":f"{dmiou:.8f}","random_val_mIoU":f"{rmiou:.8f}","EMA_domain_mIoU":f"{last_metrics.get('ema_dmiou',float('nan')):.8f}","EMA_random_mIoU":f"{last_metrics.get('ema_rmiou',float('nan')):.8f}","Student_domain_mIoU":f"{last_metrics.get('student_dmiou',float('nan')):.8f}","Student_random_mIoU":f"{last_metrics.get('student_rmiou',float('nan')):.8f}","selection_score":f"{score:.8f}","best_score":f"{best_score:.8f}","pseudo_weight":f"{pseudo_weight:.6f}","pseudo_valid_ratio":f"{pseudo_ok/max(pseudo_all,1):.8f}","noise_ignored_ratio":f"{noise_ignored/max(noise_valid,1):.8f}","learning_rate":f"{max(g['lr'] for g in optimizer.param_groups):.10g}"}
        for c,name in enumerate(CLASS_NAMES):row[f"Domain_IoU_{c+1}_{name}"]=f"{diou[c]:.8f}";row[f"Random_IoU_{c+1}_{name}"]=f"{riou[c]:.8f}"
        history.append(row);save_history(history,prefix);times.append(time.time()-started);eta=np.mean(times)*(epochs-epoch);memory=torch.cuda.max_memory_allocated()/1024**3 if device.type=="cuda" else 0
        completed=epoch==epochs or (ENABLE_EARLY_STOPPING and validate_now and patience>=EARLY_STOPPING_PATIENCE)
        save_training_resume(student,teacher,optimizer,scheduler,scaler,prefix,epoch,epochs,best_score,patience,history,last_metrics,ema_updates,noise_memory,completed)
        validation_text=f"random {rmiou:.4f} | domain {dmiou:.4f}" if validate_now else "val 延后至下一偶数 epoch"
        print(f"[{stage}] epoch {epoch:02d}/{epochs} | loss {running/max(batches,1):.4f} | {validation_text} | selected {last_metrics.get('source','none')} | IoU "+" ".join(f"{c+1}:{diou[c]:.3f}" for c in range(NUM_CLASSES))+f" | best {best_score:.4f} | lr {max(g['lr'] for g in optimizer.param_groups):.2e} | GPU {memory:.2f}GB | pseudo {pseudo_ok/max(pseudo_all,1):.3f} | ETA {eta/3600:.1f}h"+(" *best" if improved else ""))
        if completed and epoch<epochs:print(f"[{stage}] Early Stopping");break
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    with (RESULTS_DIR/f"{prefix}_best_class_iou.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f);writer.writerow(["original_id","internal_id","class_name","domain_val_IoU","random_val_IoU"])
        for c,name in enumerate(CLASS_NAMES):writer.writerow([c+1,c,name,f"{checkpoint['domain_class_iou'][c]:.8f}",f"{checkpoint['random_class_iou'][c]:.8f}"])
        writer.writerow(["mean","mean","mIoU",f"{checkpoint['domain_mIoU']:.8f}",f"{checkpoint['random_mIoU']:.8f}"])
    return checkpoint


def adaptive_thresholds(train_counts,class_iou,version):
    frequency=train_counts/train_counts.sum();rarity=np.sqrt(frequency.max()/frequency);rarity=(rarity-rarity.min())/(rarity.max()-rarity.min())
    thresholds=[]
    for c in range(NUM_CLASSES):
        iou=class_iou.get(c,.5);threshold=.93+np.clip((iou-.5)/.4,0,1)*.04-rarity[c]*.05
        thresholds.append(float(np.clip(threshold,PSEUDO_THRESHOLD_MIN,PSEUDO_THRESHOLD_MAX)))
    with (RESULTS_DIR/f"pseudo_thresholds_{version}.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["original_id","internal_id","class_name","train_frequency","domain_val_iou","threshold"])
        for c in range(NUM_CLASSES):w.writerow([c+1,c,CLASS_NAMES[c],f"{frequency[c]:.10f}",f"{class_iou[c]:.8f}",f"{thresholds[c]:.8f}"])
    return np.asarray(thresholds,np.float32)


@torch.inference_mode()
def multiview_prediction(model,image,device):
    probabilities=[];predictions=[]
    for scale in PSEUDO_SCALES:
        size=(round(image.shape[-2]*scale),round(image.shape[-1]*scale));view=F.interpolate(image,size=size,mode="bilinear",align_corners=False)
        logits=predict_sliding_logits(model,view,device);logits=F.interpolate(logits,size=image.shape[-2:],mode="bilinear",align_corners=False);p=torch.softmax(logits.float(),1);probabilities.append(p);predictions.append(p.argmax(1))
        if PSEUDO_USE_FLIP and abs(scale-1)<1e-6:
            flip=torch.flip(view,dims=[3]);logits=torch.flip(predict_sliding_logits(model,flip,device),dims=[3]);p=torch.softmax(logits.float(),1);probabilities.append(p);predictions.append(p.argmax(1))
    consistent=torch.ones_like(predictions[0],dtype=torch.bool)
    for p in predictions[1:]:consistent &= p==predictions[0]
    mean_probability=torch.stack(probabilities).mean(0);confidence,prediction=mean_probability.max(1)
    return confidence,prediction,consistent


def spatial_reliability_filter(prediction,confidence,valid):
    kept=valid.copy()
    for c in range(NUM_CLASSES):
        class_mask=prediction==c
        neighbors=ndimage.uniform_filter(class_mask.astype(np.float32),size=3,mode="nearest")*9
        required=2 if c==7 else 5
        kept[class_mask & (neighbors<required)] = False
        components,count=ndimage.label(class_mask & kept)
        if count:
            sizes=np.bincount(components.ravel());minimum=2 if c==7 else (8 if c==4 else 20)
            remove=np.flatnonzero(sizes<minimum);remove=remove[remove!=0]
            if len(remove):kept[np.isin(components,remove)]=False
    return kept


@torch.inference_mode()
def generate_pseudo_labels(model,test_loader,test_paths,thresholds,output_dir,version,device,source_epoch):
    model.eval();by_name={p.name:p for p in test_paths};records=[];rows=[];class_counts=np.zeros(NUM_CLASSES,np.int64);class_conf=np.zeros(NUM_CLASSES,np.float64)
    fields=["filename","accepted","consistent_ratio","valid_ratio_before_spatial","valid_ratio","mean_valid_confidence"]
    for c,name in enumerate(CLASS_NAMES):fields += [f"pixels_{c+1}_{name}",f"mean_confidence_{c+1}_{name}"]
    progress_path=RESULTS_DIR/f"pseudo_progress_{version}.csv";meta_path=RESULTS_DIR/f"pseudo_progress_{version}.json";processed={}
    progress_meta={"version":version,"source_epoch":int(source_epoch),"thresholds":[round(float(x),8) for x in thresholds]}
    old_meta=json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    if progress_path.is_file() and old_meta!=progress_meta:
        print(f"pseudo_{version} 来源模型或阈值已变化，清除旧的逐图进度并重新推理。")
        progress_path.unlink(missing_ok=True)
    atomic_json_save(progress_meta,meta_path)
    if progress_path.is_file():
        with progress_path.open("r",encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                if row["filename"] in by_name and (not int(row["accepted"]) or (output_dir/row["filename"]).is_file()):processed[row["filename"]]=row
        if processed:print(f"pseudo_{version} 断点恢复：跳过 {len(processed)} 张已完成图片。")
    for images,names in tqdm(test_loader,desc=f"生成 pseudo_{version}",dynamic_ncols=True):
        if len(names)!=1:raise RuntimeError("伪标签断点逻辑要求 test batch_size=1")
        name=names[0]
        if name in processed:continue
        images=images.to(device,non_blocking=True);confidence,prediction,consistent=multiview_prediction(model,images,device)
        for b,name in enumerate(names):
            pred=prediction[b].cpu().numpy().astype(np.uint8);conf=confidence[b].cpu().numpy();cons=consistent[b].cpu().numpy();before=cons&(conf>=thresholds[pred]);valid=spatial_reliability_filter(pred,conf,before);ratio=valid.mean();accepted=ratio>=PSEUDO_MIN_IMAGE_VALID_RATIO
            row={"filename":name,"accepted":int(accepted),"consistent_ratio":f"{cons.mean():.8f}","valid_ratio_before_spatial":f"{before.mean():.8f}","valid_ratio":f"{ratio:.8f}","mean_valid_confidence":f"{conf[valid].mean() if valid.any() else 0:.8f}"}
            pseudo=np.full(pred.shape,INTERNAL_IGNORE_ID,np.uint8);pseudo[valid]=pred[valid]+1
            for c,class_name in enumerate(CLASS_NAMES):
                m=valid&(pred==c);n=int(m.sum());row[f"pixels_{c+1}_{class_name}"]=n;row[f"mean_confidence_{c+1}_{class_name}"]=f"{conf[m].mean() if n else 0:.8f}"
            if accepted:
                path=output_dir/name;Image.fromarray(pseudo).save(path,format="PNG")
            write_header=not progress_path.is_file()
            with progress_path.open("a",newline="",encoding="utf-8-sig") as f:
                w=csv.DictWriter(f,fieldnames=fields)
                if write_header:w.writeheader()
                w.writerow(row)
            processed[name]=row
    rows=[processed[p.name] for p in test_paths if p.name in processed]
    if len(rows)!=len(test_paths):raise RuntimeError(f"pseudo_{version} 仅完成 {len(rows)}/{len(test_paths)} 张，保留断点后停止。")
    for row in rows:
        if int(row["accepted"]):
            name=row["filename"];path=output_dir/name;records.append(PseudoRecord(by_name[name],path,float(row["valid_ratio"])))
            for c,class_name in enumerate(CLASS_NAMES):
                n=int(row[f"pixels_{c+1}_{class_name}"]);class_counts[c]+=n;class_conf[c]+=n*float(row[f"mean_confidence_{c+1}_{class_name}"])
    accepted_names={r.mask_path.name for r in records}
    for old in output_dir.glob("*.png"):
        if old.name not in accepted_names:old.unlink()
    with (RESULTS_DIR/f"pseudo_stats_{version}.csv").open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    with (RESULTS_DIR/f"pseudo_class_stats_{version}.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["original_id","internal_id","class_name","threshold","pixels","mean_confidence"])
        for c in range(NUM_CLASSES):w.writerow([c+1,c,CLASS_NAMES[c],f"{thresholds[c]:.8f}",int(class_counts[c]),f"{class_conf[c]/max(class_counts[c],1):.8f}"])
    if not records:raise RuntimeError(f"pseudo_{version} 无图片通过筛选。")
    summary={"accepted_images":len(records),"total_images":len(test_paths),"mean_consistency":float(np.mean([float(r['consistent_ratio']) for r in rows])),"mean_valid_ratio":float(np.mean([float(r['valid_ratio']) for r in rows])),"mean_confidence":float(np.mean([float(r['mean_valid_confidence']) for r in rows if int(r['accepted'])]))}
    atomic_json_save(summary,RESULTS_DIR/f"pseudo_summary_{version}.json")
    progress_path.unlink(missing_ok=True);meta_path.unlink(missing_ok=True)
    print(f"pseudo_{version}：{len(records)}/{len(test_paths)} 张，有效率 {summary['mean_valid_ratio']:.4f}，一致率 {summary['mean_consistency']:.4f}，置信度 {summary['mean_confidence']:.4f}")
    return records,summary


def load_pseudo_labels(test_paths,output_dir,version):
    stats_path=RESULTS_DIR/f"pseudo_stats_{version}.csv";summary_path=RESULTS_DIR/f"pseudo_summary_{version}.json"
    if not stats_path.is_file() or not summary_path.is_file():raise FileNotFoundError(f"pseudo_{version} 缓存不完整")
    by_name={p.name:p for p in test_paths};records=[]
    with stats_path.open("r",encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            name=row["filename"]
            if int(row["accepted"]) and name in by_name and (output_dir/name).is_file():records.append(PseudoRecord(by_name[name],output_dir/name,float(row["valid_ratio"])))
    if not records:raise RuntimeError(f"pseudo_{version} 状态已标记完成，但没有可读取的有效 Mask。")
    summary=json.loads(summary_path.read_text(encoding="utf-8"));print(f"pseudo_{version} 已存在：恢复 {len(records)} 张，不重复推理。")
    return records,summary


def v2_is_clearly_better(v1,v2):
    gains={"confidence":v2["mean_confidence"]-v1["mean_confidence"],"consistency":v2["mean_consistency"]-v1["mean_consistency"],"valid_ratio":v2["mean_valid_ratio"]-v1["mean_valid_ratio"]}
    decision=gains["confidence"]>=V2_MIN_CONFIDENCE_GAIN and gains["consistency"]>=V2_MIN_CONSISTENCY_GAIN and gains["valid_ratio"]>=V2_MIN_VALID_RATIO_GAIN
    with (RESULTS_DIR/"pseudo_v2_decision.json").open("w",encoding="utf-8") as f:json.dump({"v1":v1,"v2":v2,"gains":gains,"run_v2_finetune":decision},f,ensure_ascii=False,indent=2)
    return decision


def mixed_weights(real_weights,pseudo_records):
    real=np.maximum(real_weights,1e-12);pseudo=np.asarray([r.valid_ratio for r in pseudo_records]);real=real/real.sum()*(1-PSEUDO_SAMPLE_FRACTION);pseudo=pseudo/pseudo.sum()*PSEUDO_SAMPLE_FRACTION;return np.r_[real,pseudo]


@torch.inference_mode()
def predict_tta_probabilities(model,image,device,tta):
    if not tta:return torch.softmax(predict_sliding_logits(model,image,device,allow_direct=True).float(),1)
    probabilities=[]
    for scale in TTA_SCALES:
        view=F.interpolate(image,scale_factor=scale,mode="bilinear",align_corners=False,recompute_scale_factor=False)
        logits=predict_sliding_logits(model,view,device);logits=F.interpolate(logits,size=image.shape[-2:],mode="bilinear",align_corners=False);probabilities.append(torch.softmax(logits.float(),1))
        flip=torch.flip(view,dims=[3]);logits=torch.flip(predict_sliding_logits(model,flip,device),dims=[3]);logits=F.interpolate(logits,size=image.shape[-2:],mode="bilinear",align_corners=False);probabilities.append(torch.softmax(logits.float(),1))
    return torch.stack(probabilities).mean(0)


@torch.inference_mode()
def predict_submission(model,test_loader,output_dir,device,tta):
    model.eval();skipped=0
    for images,names in tqdm(test_loader,desc="TTA 提交推理" if tta else "单尺度提交推理",dynamic_ncols=True):
        existing=output_dir/names[0]
        if existing.is_file():
            try:
                with Image.open(existing) as old:
                    a=np.asarray(old);valid=old.mode=="L" and old.size==(1024,1024) and a.dtype==np.uint8 and a.min()>=1 and a.max()<=8
                if valid:skipped+=1;continue
            except Exception:pass
        images=images.to(device,non_blocking=True);prediction=(predict_tta_probabilities(model,images,device,tta).argmax(1)+1).byte().cpu().numpy()[0];Image.fromarray(prediction).save(existing,format="PNG")
    if skipped:print(f"提交推理断点恢复：跳过 {skipped} 张已通过格式检查的预测。")


def prediction_distribution(directory,test_paths):
    counts=np.zeros(9,np.int64)
    for p in test_paths:
        with Image.open(directory/p.name) as image:counts += np.bincount(np.asarray(image,dtype=np.uint8).ravel(),minlength=9)[:9]
    return counts[1:9]/max(counts[1:9].sum(),1)


def validate_package_and_compare(prediction_dir,submission_path,test_paths,train_counts):
    expected=[p.name for p in test_paths];counts=np.zeros(9,np.int64)
    for test_path in test_paths:
        path=prediction_dir/test_path.name
        if not path.is_file():raise RuntimeError(f"缺少预测：{path.name}")
        with Image.open(path) as image:
            a=np.asarray(image)
            if image.format!="PNG" or image.mode!="L" or image.size!=(1024,1024) or a.dtype!=np.uint8:raise RuntimeError(f"提交格式错误：{path.name}")
            ids=np.unique(a)
            if ids.min()<1 or ids.max()>8:raise RuntimeError(f"提交 ID 非 1–8：{path.name} {ids.tolist()}")
            counts += np.bincount(a.ravel(),minlength=9)[:9]
    temporary=submission_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temporary,"w",zipfile.ZIP_DEFLATED) as z:
        for name in expected:z.write(prediction_dir/name,arcname=name)
    with zipfile.ZipFile(temporary) as z:
        if len(z.namelist())!=len(expected) or set(z.namelist())!=set(expected) or z.testzip() is not None or any("/" in n or "\\" in n for n in z.namelist()):raise RuntimeError("zip 检查失败")
    os.replace(temporary,submission_path)
    train_fraction=train_counts/train_counts.sum();current=counts[1:9]/counts[1:9].sum();comparisons={"train_gt":train_fraction,"current":current}
    for name,path in [("experiment_2",PROJECT_ROOT/"第二次实验_SegFormerB1_伪标签/results/test_predictions"),("experiment_3",PROJECT_ROOT/"第三次实验_SegFormerB2_半监督增强/results/test_predictions")]:
        if path.is_dir() and all((path/p.name).is_file() for p in test_paths):comparisons[name]=prediction_distribution(path,test_paths)
    with (RESULTS_DIR/f"{submission_path.stem}_class_distribution.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["original_id","class_name",*comparisons.keys(),"warning"])
        for c,class_name in enumerate(CLASS_NAMES):
            warning=""
            if current[c]<.20*train_fraction[c]:warning="ALERT: almost disappeared"
            elif current[c]>3*train_fraction[c]:warning="ALERT: abnormal increase"
            w.writerow([c+1,class_name,*[f"{v[c]:.8f}" for v in comparisons.values()],warning])
            if warning:print(f"警告：{class_name} {warning}，train={train_fraction[c]:.4f}, submission={current[c]:.4f}")
    print(f"提交检查通过：{submission_path}")


def build_model_with_fallback(device,smoke=False):
    variants=[PREFERRED_VARIANT]+(["base"] if ALLOW_BASE_FALLBACK_AFTER_CONFIRMED_OOM and PREFERRED_VARIANT!="base" else [])
    last_error=None
    for variant in variants:
        try:
            model=DinoMask2Former(variant).to(device)
            return model
        except torch.cuda.OutOfMemoryError as exc:
            last_error=exc;print(f"DINOv2-{variant} 构建 OOM。");gc.collect();torch.cuda.empty_cache()
            if variant=="large":continue
            raise
    raise RuntimeError("DINOv2-L/Base 均无法构建") from last_error


def smoke_test(image_paths,mask_paths,test_paths,class_weights,crop_weights,device):
    print("\n开始短流程检查；不会正式训练。")
    record=SampleRecord(image_paths[0],mask_paths[0],False,0);loader=make_loader([record],crop_weights,True,np.ones(1),batch_size=1)
    large_confirmed_oom=False
    try:
        model=DinoMask2Former("large").to(device);teacher=copy.deepcopy(model).to(device).eval();optimizer=torch.optim.AdamW(model_parameter_groups(model));criterion=TrainingLoss(torch.as_tensor(class_weights,device=device));strong,weak,target,_,_,_=next(iter(loader));strong,target=strong.to(device),target.to(device)
        torch.cuda.reset_peak_memory_stats();step_started=time.time()
        with torch.amp.autocast(device_type=device.type,dtype=amp_dtype(device),enabled=device.type=="cuda"):
            loss,logits,outputs=criterion(model,strong,target,True)
        loss.backward();optimizer.step();update_ema(teacher,model,EMA_DECAY)
        step_seconds=time.time()-step_started;peak=torch.cuda.max_memory_allocated()/1024**3;loss_value=float(loss.detach());forward_shape=tuple(logits.shape);query_mask_shape=tuple(outputs.masks_queries_logits.shape);print(f"DINOv2-L 单 batch forward/backward 通过：loss={loss_value:.4f}，dense={forward_shape}，query_class={tuple(outputs.class_queries_logits.shape)}，query_mask={query_mask_shape}，峰值={peak:.2f}GB，step={step_seconds:.2f}s")
        optimizer.zero_grad(set_to_none=True);del loss,logits,outputs;model.eval();direct_input=F.interpolate(strong,size=(1024,1024),mode="bilinear",align_corners=False);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();direct_started=time.time()
        try:
            with torch.inference_mode(),torch.amp.autocast(device_type=device.type,dtype=amp_dtype(device),enabled=device.type=="cuda"):
                direct_output=model(direct_input);direct_logits=semantic_logits(direct_output,(1024,1024))
            direct_1024_seconds=time.time()-direct_started;direct_1024_peak=torch.cuda.max_memory_allocated()/1024**3;direct_1024_ok=direct_logits.shape==(1,NUM_CLASSES,1024,1024);print(f"1024 整图推理通过：{direct_1024_seconds:.2f}s，峰值 {direct_1024_peak:.2f}GB")
            del direct_output,direct_logits
        except torch.cuda.OutOfMemoryError:
            direct_1024_ok=False;direct_1024_seconds=None;direct_1024_peak=None;print("1024 整图推理 OOM，继续使用 768 overlap sliding-window。")
        batch2_ok=False;batch2_seconds=None;batch2_peak=None
        active="large";del direct_input,teacher,optimizer;gc.collect();torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        large_confirmed_oom=True;print("DINOv2-L 在真实 768 crop + optimizer + EMA 配置下确认 OOM，按约定回退 DINOv2-B。");gc.collect();torch.cuda.empty_cache();model=DinoMask2Former("base").to(device);active="base"
        criterion=TrainingLoss(torch.as_tensor(class_weights,device=device));strong,_,target,_,_,_=next(iter(loader));strong,target=strong.to(device),target.to(device)
        with torch.amp.autocast(device_type=device.type,dtype=amp_dtype(device),enabled=device.type=="cuda"):loss,logits,outputs=criterion(model,strong,target,True)
        loss.backward();loss_value=float(loss);forward_shape=tuple(logits.shape);query_mask_shape=tuple(outputs.masks_queries_logits.shape);direct_1024_ok=False;direct_1024_seconds=None;direct_1024_peak=None;batch2_ok=False;batch2_seconds=None;batch2_peak=None;print(f"DINOv2-B forward/backward 通过：loss={loss_value:.4f}，dense={forward_shape}")
    if forward_shape[-2:]!=(CROP_SIZE,CROP_SIZE) or not math.isfinite(loss_value):raise RuntimeError("输出尺寸或 loss 异常")
    model.eval();validation_loader=make_loader([record],crop_weights,False,batch_size=1,workers=0);validation_loss,validation_miou,_=validate(model,validation_loader,device,"1024 整图验证检查")
    if not math.isfinite(validation_loss) or not math.isfinite(validation_miou):raise RuntimeError("1024 整图验证流程异常")
    small_test=make_test_loader(test_paths[:1],workers=0);images,names=next(iter(small_test));images=images.to(device)
    with torch.inference_mode():
        view=F.interpolate(images,size=(224,224),mode="bilinear",align_corners=False);out=model(view);small_logits=semantic_logits(out,(224,224));prob=torch.softmax(small_logits,1);conf,pred=prob.max(1)
        conf_np=conf[0].cpu().numpy();pred_np=pred[0].cpu().numpy().astype(np.uint8);valid=conf_np>=.80
        valid=spatial_reliability_filter(pred_np,conf_np,valid);pseudo=np.full((224,224),255,np.uint8);pseudo[valid]=pred_np[valid]+1
    if not set(np.unique(pseudo)).issubset(set(range(1,9))|{255}):raise RuntimeError("伪标签小样本 ID 异常")
    smoke_dir=RESULTS_DIR/"smoke_submission";smoke_dir.mkdir(exist_ok=True);dummy=np.ones((1024,1024),np.uint8);Image.fromarray(dummy).save(smoke_dir/names[0],format="PNG")
    with Image.open(smoke_dir/names[0]) as image:
        if image.mode!="L" or image.size!=(1024,1024) or np.asarray(image).dtype!=np.uint8:raise RuntimeError("submission 小样本格式失败")
    smoke_zip=RESULTS_DIR/"smoke_submission.zip"
    with zipfile.ZipFile(smoke_zip,"w",zipfile.ZIP_DEFLATED) as archive:archive.write(smoke_dir/names[0],arcname=names[0])
    with zipfile.ZipFile(smoke_zip,"r") as archive:
        if archive.testzip() is not None or archive.namelist()!=[names[0]]:raise RuntimeError("submission ZIP 小样本结构失败")
    smoke_resume=RESULTS_DIR/"smoke_training_resume.pth";tiny=nn.Linear(2,2).to(device);tiny_teacher=copy.deepcopy(tiny);tiny_optimizer=torch.optim.AdamW(tiny.parameters());tiny_scheduler=torch.optim.lr_scheduler.LambdaLR(tiny_optimizer,lambda _:1.0);tiny_scaler=torch.amp.GradScaler(device.type,enabled=False)
    tiny_optimizer.zero_grad();tiny(torch.ones(1,2,device=device)).sum().backward();tiny_optimizer.step();tiny_scheduler.step()
    save_training_resume(tiny,tiny_teacher,tiny_optimizer,tiny_scheduler,tiny_scaler,"smoke",1,2,.5,0,[],None,1,None,False,smoke_resume)
    restored = torch.load(smoke_resume, map_location="cpu", weights_only=False)
    restore_rng_state(restored.get("rng_state"))
    required={"student_state_dict","teacher_state_dict","optimizer_state_dict","scheduler_state_dict","scaler_state_dict","epoch","rng_state"}
    if not required.issubset(restored) or restored["epoch"]!=1:raise RuntimeError("断点续训 checkpoint 小样本检查失败")
    tiny_copy=nn.Linear(2,2).to(device);tiny_copy_optimizer=torch.optim.AdamW(tiny_copy.parameters());load_compact_resume_state(tiny_copy,restored["student_state_dict"]);tiny_copy_optimizer.load_state_dict(restored["optimizer_state_dict"])
    if any(not torch.equal(a,b) for a,b in zip(tiny.parameters(),tiny_copy.parameters())):raise RuntimeError("断点模型参数恢复失败")
    smoke_resume.unlink(missing_ok=True)
    profile={"checked_at":time.strftime("%Y-%m-%d %H:%M:%S"),"preferred_variant":"large","active_variant":active,"large_confirmed_oom":large_confirmed_oom,"crop_size":CROP_SIZE,"batch_size":BATCH_SIZE,"gradient_accumulation":GRADIENT_ACCUMULATION,"peak_allocated_gb":peak if active=="large" else torch.cuda.max_memory_allocated()/1024**3 if device.type=="cuda" else 0,"single_step_seconds":step_seconds if active=="large" else None,"batch2_training_ok":batch2_ok,"batch2_step_seconds":batch2_seconds,"batch2_peak_gb":batch2_peak,"direct_1024_inference":direct_1024_ok,"direct_1024_seconds":direct_1024_seconds,"direct_1024_peak_gb":direct_1024_peak,"forward_shape":list(forward_shape),"mask2former_query_mask_shape":list(query_mask_shape)}
    with HARDWARE_PROFILE_PATH.open("w",encoding="utf-8") as f:json.dump(profile,f,ensure_ascii=False,indent=2)
    print("路径、标签、预训练权重、GPU、单 batch forward/backward、Loss、输出尺寸、伪标签、断点续训与提交格式检查全部通过。未开始正式训练。")


def full_pipeline(image_paths,mask_paths,test_paths,per_image_counts,ignore_counts,device):
    state=load_pipeline_state()
    train_features,test_features=compute_domain_features(image_paths,test_paths);train_indices,domain_indices,random_indices=build_domain_splits(image_paths,per_image_counts,train_features,test_features);class_weights,real_weights,crop_weights=save_class_statistics(per_image_counts,ignore_counts,train_indices)
    train_records=[SampleRecord(image_paths[i],mask_paths[i],False,int(i)) for i in train_indices];domain_records=[SampleRecord(image_paths[i],mask_paths[i],False,int(i)) for i in domain_indices];random_records=[SampleRecord(image_paths[i],mask_paths[i],False,int(i)) for i in random_indices]
    train_loader=make_loader(train_records,crop_weights,True,real_weights,10);domain_loader=make_loader(domain_records,crop_weights,False,workers=EVAL_WORKERS);random_loader=make_loader(random_records,crop_weights,False,workers=EVAL_WORKERS);test_loader=make_test_loader(test_paths)
    active=PREFERRED_VARIANT
    if HARDWARE_PROFILE_PATH.is_file():active=json.loads(HARDWARE_PROFILE_PATH.read_text(encoding="utf-8")).get("active_variant",active)
    gate_path = RESULTS_DIR / "architecture_learning_gate.json"
    gate_ok = False
    if gate_path.is_file():
        try:
            gate = json.loads(gate_path.read_text(encoding="utf-8")); gate_ok = gate.get("run_signature") == RUN_SIGNATURE and gate.get("variant", active) == active and bool(gate.get("passed"))
        except (OSError, json.JSONDecodeError):
            gate_ok = False
    if not gate_ok:
        gate_model = DinoMask2Former(active).to(device)
        architecture_learning_gate(gate_model,image_paths,mask_paths,per_image_counts,crop_weights,class_weights,device)
        del gate_model;gc.collect();torch.cuda.empty_cache();set_seed(SEED)
    student=DinoMask2Former(active).to(device);teacher=copy.deepcopy(student).to(device).eval();[p.requires_grad_(False) for p in teacher.parameters()];noise=ConflictMemory(len(image_paths))
    supervised_epoch_done=int(state.get("completed_phases",{}).get("supervised",{}).get("completed_epoch",0))
    if phase_is_completed(state,"supervised",BEST_SUPERVISED_PATH) and supervised_epoch_done>=SUPERVISED_EPOCHS:
        print("[Supervised] pipeline 已完成，跳过训练。");supervised=torch.load(BEST_SUPERVISED_PATH,map_location="cpu",weights_only=False)
    else:
        supervised=train_stage(student,teacher,train_loader,domain_loader,random_loader,class_weights,device,"Supervised","supervised",SUPERVISED_EPOCHS,BEST_SUPERVISED_PATH,(0,0),noise_memory=noise);mark_phase_completed(state,"supervised",{"best_epoch":int(supervised["epoch"]),"completed_epoch":SUPERVISED_EPOCHS})
    load_checkpoint(student,BEST_SUPERVISED_PATH,device);load_checkpoint(teacher,BEST_SUPERVISED_PATH,device)
    if float(supervised["random_mIoU"])<MIN_RANDOM_MIOU_FOR_PSEUDO or float(supervised["domain_mIoU"])<MIN_DOMAIN_MIOU_FOR_PSEUDO:
        raise RuntimeError(f"监督最佳模型质量门禁未通过：random-val={supervised['random_mIoU']:.4f}, domain-val={supervised['domain_mIoU']:.4f}；为避免生成空/错误伪标签，流程已停在监督阶段。")
    if phase_is_completed(state,"pseudo_v1",RESULTS_DIR/"pseudo_summary_v1.json"):
        pseudo_v1,summary_v1=load_pseudo_labels(test_paths,PSEUDO_V1_DIR,"v1")
    else:
        thresholds=adaptive_thresholds(per_image_counts[train_indices].sum(0),supervised["domain_class_iou"],"v1");pseudo_v1,summary_v1=generate_pseudo_labels(teacher,test_loader,test_paths,thresholds,PSEUDO_V1_DIR,"v1",device,supervised["epoch"]);mark_phase_completed(state,"pseudo_v1",summary_v1)
    records=train_records+[SampleRecord(r.image_path,r.mask_path,True,-1) for r in pseudo_v1];weights=mixed_weights(real_weights,pseudo_v1);mixed_loader=make_loader(records,crop_weights,True,weights,20)
    initial=(supervised["domain_mIoU"],supervised["random_mIoU"],supervised["domain_class_iou"],supervised["random_class_iou"])
    semi_epoch_done=int(state.get("completed_phases",{}).get("semi_v1",{}).get("completed_epoch",0))
    if phase_is_completed(state,"semi_v1",BEST_EMA_V1_PATH) and semi_epoch_done>=SEMISUPERVISED_EPOCHS:
        print("[Teacher-Student] pipeline 已完成，跳过训练。");semi=torch.load(BEST_EMA_V1_PATH,map_location="cpu",weights_only=False)
    else:
        semi=train_stage(student,teacher,mixed_loader,domain_loader,random_loader,class_weights,device,"Teacher-Student","semi_v1",SEMISUPERVISED_EPOCHS,BEST_EMA_V1_PATH,PSEUDO_WEIGHT_RANGE,initial_best=initial);mark_phase_completed(state,"semi_v1",{"best_epoch":int(semi["epoch"]),"completed_epoch":SEMISUPERVISED_EPOCHS})
    load_checkpoint(student,BEST_EMA_V1_PATH,device);load_checkpoint(teacher,BEST_EMA_V1_PATH,device)
    if phase_is_completed(state,"pseudo_v2",RESULTS_DIR/"pseudo_summary_v2.json"):
        pseudo_v2,summary_v2=load_pseudo_labels(test_paths,PSEUDO_V2_DIR,"v2")
    else:
        thresholds_v2=adaptive_thresholds(per_image_counts[train_indices].sum(0),semi["domain_class_iou"],"v2");pseudo_v2,summary_v2=generate_pseudo_labels(teacher,test_loader,test_paths,thresholds_v2,PSEUDO_V2_DIR,"v2",device,semi["epoch"]);mark_phase_completed(state,"pseudo_v2",summary_v2)
    run_fine=v2_is_clearly_better(summary_v1,summary_v2)
    if phase_is_completed(state,"final_model",BEST_EMA_PATH):
        print("[Final model] pipeline 已完成，跳过 Fine-tune。")
    elif run_fine:
        print("V2 三项可靠性均明显改善，执行一次短 Fine-tune。")
        records=train_records+[SampleRecord(r.image_path,r.mask_path,True,-1) for r in pseudo_v2];weights=mixed_weights(real_weights,pseudo_v2);loader=make_loader(records,crop_weights,True,weights,30);initial=(semi["domain_mIoU"],semi["random_mIoU"],semi["domain_class_iou"],semi["random_class_iou"]);fine=train_stage(student,teacher,loader,domain_loader,random_loader,class_weights,device,"V2 Fine-tune","fine_v2",OPTIONAL_V2_EPOCHS,BEST_EMA_PATH,(.20,.35),initial_best=initial);mark_phase_completed(state,"final_model",{"fine_tuned":True,"best_epoch":int(fine["epoch"]),"completed_epoch":OPTIONAL_V2_EPOCHS})
    else:
        print("V2 未同时改善置信度、一致率和有效率；按计划跳过继续伪标签训练。")
        checkpoint=torch.load(BEST_EMA_V1_PATH,map_location="cpu",weights_only=False);atomic_torch_save(checkpoint,BEST_EMA_PATH);mark_phase_completed(state,"final_model",{"fine_tuned":False})
    load_checkpoint(teacher,BEST_EMA_PATH,device)
    if phase_is_completed(state,"submission_single",SUBMISSION_SINGLE_PATH):print("submission_single.zip 已完成，跳过。")
    else:predict_submission(teacher,test_loader,PRED_SINGLE_DIR,device,False);validate_package_and_compare(PRED_SINGLE_DIR,SUBMISSION_SINGLE_PATH,test_paths,per_image_counts.sum(0));mark_phase_completed(state,"submission_single")
    if phase_is_completed(state,"submission_tta",SUBMISSION_TTA_PATH):print("submission_tta.zip 已完成，跳过。")
    else:predict_submission(teacher,test_loader,PRED_TTA_DIR,device,True);validate_package_and_compare(PRED_TTA_DIR,SUBMISSION_TTA_PATH,test_paths,per_image_counts.sum(0));mark_phase_completed(state,"submission_tta")


def save_experiment_config():
    config={"run_signature":RUN_SIGNATURE,"official_scores":OFFICIAL_SCORES,"architecture":"DINOv2-L + gated top-down FPN + Mask2Former + dense semantic head","hardware_profile":"RTX 5060 Laptop 8GB","preferred_pretrained":LARGE_MODEL_ID,"fallback":BASE_MODEL_ID,"crop_size":CROP_SIZE,"batch_size":BATCH_SIZE,"gradient_accumulation":GRADIENT_ACCUMULATION,"training_workers":NUM_WORKERS,"evaluation_workers":EVAL_WORKERS,"gradient_checkpointing":USE_GRADIENT_CHECKPOINTING,"direct_inference_max_side":DIRECT_INFERENCE_MAX_SIDE,"validation_and_pseudo_inference":"768 overlap sliding-window","single_submission_inference":"direct 1024","validation_loss_size":VALIDATION_LOSS_SIZE,"validation_miou_size":"original 1024x1024","epochs":{"supervised":SUPERVISED_EPOCHS,"semi_supervised":SEMISUPERVISED_EPOCHS,"optional_v2":OPTIONAL_V2_EPOCHS},"validation_interval":VALIDATION_INTERVAL,"early_stopping":ENABLE_EARLY_STOPPING,"automatic_resume":True,"resume_checkpoint":RESUME_CHECKPOINT_PATH.name,"pipeline_state":PIPELINE_STATE_PATH.name,"label_mapping":"original 0->255; 1-8->internal 0-7","domain_validation":{"clusters":DOMAIN_CLUSTERS,"domain_val_target":DOMAIN_VAL_TARGET,"random_val_fraction":RANDOM_VAL_FRACTION,"selection":"test_1-proportional visual tails with class-distribution constraint"},"loss":"0.65 weighted CE + 0.30 Lovasz + 0.03 layer-averaged Mask2Former query loss","query_fusion":{"initial":QUERY_FUSION_INITIAL,"maximum":QUERY_FUSION_MAX},"lr_warmup_updates":LR_WARMUP_UPDATES,"ema_decay":EMA_DECAY,"ema_schedule":EMA_SCHEDULE_VERSION,"student_ema_dual_validation_epochs":EMA_DIAGNOSTIC_EPOCHS,"rare_sampler_unique_coverage":RCS_UNIQUE_COVERAGE,"seed":SEED}
    atomic_json_save(config,RESULTS_DIR/"experiment_config.json")


def main():
    create_output_directories();save_experiment_config();set_seed(SEED);image_dir,mask_dir,test_dir=find_data_directories();smoke=os.environ.get("UAV_DINO_SMOKE")=="1";images,masks,tests=validate_data(image_dir,mask_dir,test_dir,full_scan=not smoke);device=choose_device();counts,ignores=compute_dataset_statistics(masks)
    if smoke:
        train_indices=np.arange(len(images));class_weights,_,crop_weights=save_class_statistics(counts,ignores,train_indices);smoke_test(images,masks,tests,class_weights,crop_weights,device);return
    full_pipeline(images,masks,tests,counts,ignores,device)


if __name__ == "__main__":
    main()
