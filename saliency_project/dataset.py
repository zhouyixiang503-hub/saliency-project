import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SampleMeta:
    """保存样本的元信息，便于调试/按类别统计。"""
    category: str
    filename: str
    img_path: str
    gt_path: str


def _is_image_file(name: str) -> bool:
    """鲁棒过滤：只接收常见图片后缀。"""
    ext = os.path.splitext(name)[1].lower()
    return ext in [".jpg", ".jpeg", ".png", ".bmp"]


def _safe_listdir(path: str) -> List[str]:
    """鲁棒 listdir：不存在就报清晰错误。"""
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Directory not found: {path}")
    return os.listdir(path)


def _read_rgb(path: str) -> np.ndarray:
    """
    读彩色图，返回 RGB uint8 [H,W,3]。
    为什么用 cv2：
    - 更快、更稳定
    - 后面 resize 插值好控制
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def _read_gray(path: str) -> np.ndarray:
    """
    读灰度显著图，返回 uint8 [H,W]。
    """
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(f"Failed to read grayscale image: {path}")
    return g


def _resize_img(img: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """
    resize 彩色图：用双线性插值（更平滑）。
    size_hw = (H, W)
    """
    h, w = size_hw
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def _resize_mask(mask: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """
    resize 显著图：用双线性插值（显著图本质是连续值的“密度/热力”）。
    注意：如果你的 GT 是离散标签，才用最近邻；这里不是。
    """
    h, w = size_hw
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)


def _to_tensor_image(img_rgb: np.ndarray) -> torch.Tensor:
    """
    [H,W,3] uint8 -> [3,H,W] float32 in [0,1]
    """
    img = img_rgb.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # CHW
    return torch.from_numpy(img)


def _to_tensor_mask(mask_gray: np.ndarray) -> torch.Tensor:
    """
    [H,W] uint8 -> [1,H,W] float32 in [0,1]
    归一化方式：/255
    - 简单可靠
    - 后续你也可以改成“sum=1 的概率分布”，用于 KL 等指标
    """
    m = mask_gray.astype(np.float32) / 255.0
    m = np.expand_dims(m, axis=0)  # 1HW
    return torch.from_numpy(m)


class SaliencyDataset(Dataset):
    """
    读取显著性预测数据集：
    ROOT/
      Stimuli/<category>/*.jpg
      FIXATIONMAPS/<category>/*.jpg
    """

    def __init__(
        self,
        root: str,
        size_hw: Tuple[int, int] = (256, 256),
        categories: Optional[List[str]] = None,
        strict_pairing: bool = True,
    ):
        """
        root: 例如 '3-Saliency-TrainSet'
        size_hw: 统一 resize 到 (H,W)
        categories: 只训练某些类别（可选）
        strict_pairing: 是否严格要求 Stimuli 和 GT 文件名一一对应
        """
        self.root = root
        self.size_hw = size_hw
        self.stim_root = os.path.join(root, "Stimuli")
        self.gt_root = os.path.join(root, "FIXATIONMAPS")

        # 1) 检查目录存在（失败要给清晰错误）
        _safe_listdir(self.stim_root)
        _safe_listdir(self.gt_root)

        # 2) 列出类别
        all_cats = sorted([
            d for d in _safe_listdir(self.stim_root)
            if os.path.isdir(os.path.join(self.stim_root, d))
        ])

        if categories is None:
            self.categories = all_cats
        else:
            # 只取交集，且保持稳定排序
            missing = [c for c in categories if c not in all_cats]
            if missing:
                raise ValueError(f"These categories are not found in Stimuli: {missing}")
            self.categories = sorted(categories)

        # 3) 构建样本索引：把每张图的 Stimuli 路径和 GT 路径配对好
        self.samples: List[SampleMeta] = []
        for cat in self.categories:
            stim_cat = os.path.join(self.stim_root, cat)
            gt_cat = os.path.join(self.gt_root, cat)

            # GT 类别文件夹必须存在，否则数据集不完整
            if not os.path.isdir(gt_cat):
                raise FileNotFoundError(f"GT category folder missing: {gt_cat}")

            stim_files = sorted([f for f in _safe_listdir(stim_cat) if _is_image_file(f)])
            if len(stim_files) == 0:
                raise RuntimeError(f"No images found in: {stim_cat}")

            for fname in stim_files:
                img_path = os.path.join(stim_cat, fname)
                gt_path = os.path.join(gt_cat, fname)

                if strict_pairing and (not os.path.isfile(gt_path)):
                    raise FileNotFoundError(
                        f"Paired GT not found for {img_path}\nExpected: {gt_path}\n"
                        f"If extensions differ, set strict_pairing=False and implement mapping."
                    )

                # 非严格模式：跳过无 GT 的样本（更鲁棒，但你要知道自己在跳）
                if (not strict_pairing) and (not os.path.isfile(gt_path)):
                    continue

                self.samples.append(SampleMeta(cat, fname, img_path, gt_path))

        if len(self.samples) == 0:
            raise RuntimeError("No valid samples were indexed. Check your dataset structure.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        meta = self.samples[idx]

        img = _read_rgb(meta.img_path)
        gt = _read_gray(meta.gt_path)

        # 统一尺寸：训练时必须固定 H,W 才能 batch
        img = _resize_img(img, self.size_hw)
        gt = _resize_mask(gt, self.size_hw)

        # 转 tensor
        img_t = _to_tensor_image(img)          # [3,H,W]
        gt_t = _to_tensor_mask(gt)             # [1,H,W]

        # 给一点 meta，后面做分类别评估/排错会救命
        info = {
            "category": meta.category,
            "filename": meta.filename,
            "img_path": meta.img_path,
            "gt_path": meta.gt_path,
        }
        return img_t, gt_t, info