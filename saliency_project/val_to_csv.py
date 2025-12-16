# val_to_csv.py
# 极端鲁棒：不依赖 infos 结构；兼容不同 Dataset __init__；兼容 batch 结构；自动导出 CSV

import os
import re
import csv
import time
import math
import inspect
import argparse
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from dataset import SaliencyDataset
from model import MiniUNet
import metric as M


# ---------------------------
# 1) 工具：安全取 metric 函数
# ---------------------------
def _pick_metric_func(module, candidates: List[str]):
    for name in candidates:
        if hasattr(module, name):
            return getattr(module, name), name
    raise AttributeError(f"metric.py 找不到这些函数名: {candidates}")


def _get_cc_kl_funcs():
    # CC 候选
    cc_func, cc_name = _pick_metric_func(M, [
        "CC", "cc", "corr_coeff", "correlation_coefficient",
        "calc_cc_score", "calc_CC", "cc_score",
    ])
    # KL 候选（常见：KL / KLD / kl_div）
    kl_func, kl_name = _pick_metric_func(M, [
        "KL", "KLD", "kl", "kl_div", "kl_divergence",
        "calc_kl", "calc_KL", "calc_kld", "KLD_score",
    ])
    return (cc_func, cc_name), (kl_func, kl_name)


# ---------------------------
# 2) 工具：尽可能“猜” dataset 的构造参数
# ---------------------------
def _build_dataset(split_dir: str) -> SaliencyDataset:
    """
    兼容不同实现的 SaliencyDataset.__init__ 参数名：
    - split_dir / root / root_dir / data_dir / base_dir / dataset_dir 等
    - 或者无参（dataset 内部默认路径）
    """
    sig = inspect.signature(SaliencyDataset.__init__)
    params = list(sig.parameters.keys())  # 包含 self
    params = [p for p in params if p != "self"]

    # 常见参数名优先顺序
    candidate_names = [
        "split_dir", "root", "root_dir", "data_dir", "base_dir",
        "dataset_dir", "dir", "path",
    ]

    kwargs = {}
    for name in candidate_names:
        if name in params:
            kwargs[name] = split_dir
            break

    try:
        if kwargs:
            return SaliencyDataset(**kwargs)
        else:
            # 尝试无参构造（有些人写死默认路径）
            return SaliencyDataset()
    except TypeError:
        # 最后兜底：尝试把 split_dir 当作第一个位置参数
        try:
            return SaliencyDataset(split_dir)
        except Exception as e:
            raise RuntimeError(
                f"无法构造 SaliencyDataset。split_dir={split_dir}, __init__参数={params}, 错误={e}"
            )


# ---------------------------
# 3) 工具：拆 batch（不依赖 infos）
# ---------------------------
def _to_tensor(x: Any) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if torch.is_tensor(x):
        return x
    return None


def _find_first_tensor(obj: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (list, tuple)):
        for v in obj:
            t = _find_first_tensor(v)
            if t is not None:
                return t
    if isinstance(obj, dict):
        for v in obj.values():
            t = _find_first_tensor(v)
            if t is not None:
                return t
    return None


def _extract_img_gt_info(batch: Any) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """
    目标：得到 (imgs, gts, info)
    - batch 可能是 (img, gt) / (img, gt, info) / dict / 其它
    """
    if isinstance(batch, dict):
        # 尽量找 key
        key_map = {
            "img": ["img", "image", "imgs", "images", "x", "input"],
            "gt":  ["gt", "gts", "mask", "saliency", "y", "target", "label", "map"],
            "info":["info", "meta", "infos", "paths", "path"],
        }

        def pick(keys):
            for k in keys:
                if k in batch:
                    return batch[k]
            return None

        img = pick(key_map["img"])
        gt  = pick(key_map["gt"])
        info = pick(key_map["info"])

        # 如果没找到，退化到“找两个 tensor”
        if img is None or gt is None:
            tensors = []
            for v in batch.values():
                t = _find_first_tensor(v)
                if t is not None:
                    tensors.append(t)
            if len(tensors) >= 2:
                img, gt = tensors[0], tensors[1]
            else:
                raise RuntimeError("无法从 dict batch 中提取 img/gt")

        return img, gt, info

    if isinstance(batch, (list, tuple)):
        # 常见： (img, gt) 或 (img, gt, info)
        if len(batch) >= 2 and torch.is_tensor(batch[0]) and torch.is_tensor(batch[1]):
            img, gt = batch[0], batch[1]
            info = batch[2] if len(batch) >= 3 else None
            return img, gt, info

        # 否则：在里面找前两个 tensor
        tensors = []
        for v in batch:
            t = _find_first_tensor(v)
            if t is not None:
                tensors.append(t)
        if len(tensors) >= 2:
            img, gt = tensors[0], tensors[1]
            info = batch[2] if len(batch) >= 3 else None
            return img, gt, info

    # 最后兜底
    raise RuntimeError(f"无法解析 batch 结构: {type(batch)}")


# ---------------------------
# 4) 工具：从任意 info / 路径猜 category
# ---------------------------
_CAT_PATTERNS = [
    re.compile(r"/Stimuli/([^/]+)/", re.IGNORECASE),
    re.compile(r"/FIXATIONMAPS/([^/]+)/", re.IGNORECASE),
    re.compile(r"/FixationMaps/([^/]+)/", re.IGNORECASE),
    re.compile(r"/images/([^/]+)/", re.IGNORECASE),
    re.compile(r"/labels/([^/]+)/", re.IGNORECASE),
]


def _guess_category_from_anything(info_item: Any) -> str:
    """
    不依赖 info 结构：
    - dict：尝试 category / 类似字段；否则从里面的 path 字符串猜
    - str：直接用正则猜
    - list/tuple：遍历尝试
    """
    if info_item is None:
        return "unknown"

    if isinstance(info_item, str):
        for pat in _CAT_PATTERNS:
            m = pat.search(info_item.replace("\\", "/"))
            if m:
                return m.group(1)
        return "unknown"

    if isinstance(info_item, dict):
        # 先看常见字段
        for k in ["category", "cat", "class", "label", "scene", "type"]:
            if k in info_item and isinstance(info_item[k], str) and info_item[k].strip():
                return info_item[k].strip()
        # 再遍历值里找 path 字符串
        for v in info_item.values():
            if isinstance(v, str):
                c = _guess_category_from_anything(v)
                if c != "unknown":
                    return c
            elif isinstance(v, (list, tuple, dict)):
                c = _guess_category_from_anything(v)
                if c != "unknown":
                    return c
        return "unknown"

    if isinstance(info_item, (list, tuple)):
        for v in info_item:
            c = _guess_category_from_anything(v)
            if c != "unknown":
                return c
        return "unknown"

    return "unknown"


def _guess_categories_for_batch(info: Any, batch_size: int) -> List[str]:
    """
    输出一个长度=batch_size 的 category list。
    不依赖 info：没 info 就全 unknown。
    """
    if info is None:
        return ["unknown"] * batch_size

    # 如果 info 是 list/tuple 且长度匹配 batch
    if isinstance(info, (list, tuple)) and len(info) == batch_size:
        return [_guess_category_from_anything(x) for x in info]

    # 如果 info 是 dict：可能是“批量字段”（如 path: [..]）
    if isinstance(info, dict):
        # 1) 如果里面某个值是长度=batch 的 list，优先用它猜
        for v in info.values():
            if isinstance(v, (list, tuple)) and len(v) == batch_size:
                return [_guess_category_from_anything(x) for x in v]
        # 2) 否则按整包同一个 category 处理
        c = _guess_category_from_anything(info)
        return [c] * batch_size

    # 其它情况：整包同一个
    c = _guess_category_from_anything(info)
    return [c] * batch_size


# ---------------------------
# 5) 工具：保证 pred/gt 是概率分布（KL 要求）
# ---------------------------
def _safe_normalize_map(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    输入: [B,1,H,W] 或 [B,H,W]
    输出: 同形状，确保非负且 sum=1（按每张图）
    """
    if x.dim() == 4:
        x = x[:, 0]  # -> [B,H,W]
    x = x.float()

    # 处理 NaN/Inf
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # 允许模型输出为 logits：做 relu 防负
    x = torch.relu(x)

    s = x.flatten(1).sum(dim=1).clamp_min(eps)  # [B]
    x = x / s[:, None, None]
    return x


# ---------------------------
# 6) 主流程：评测 + 写 CSV
# ---------------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_dir", type=str, default="3-Saliency-TestSet",
                    help="验证/测试集目录（比如 3-Saliency-TestSet 或你自己分出来的 val 目录）")
    ap.add_argument("--ckpt", type=str, default="ckpt/best.pth",
                    help="模型权重路径")
    ap.add_argument("--out", type=str, default="runs/val_metrics.csv",
                    help="输出 CSV 路径")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)  # Mac/MPS 推荐 0
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 张，0 表示全量")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    # dataset
    ds = _build_dataset(args.split_dir)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=False)

    # model
    model = MiniUNet().to(device)
    if os.path.exists(args.ckpt):
        state = torch.load(args.ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        print(f"Loaded ckpt: {args.ckpt}")
    else:
        print(f"WARNING: ckpt not found: {args.ckpt} (将用随机初始化，结果无意义)")
    model.eval()

    (cc_func, cc_name), (kl_func, kl_name) = _get_cc_kl_funcs()
    print(f"Using metrics: CC={cc_name}, KL={kl_name}")

    # out path
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # 写 CSV
    fieldnames = ["index", "category", "cc", "kl"]
    rows = []

    global_idx = 0
    for batch in dl:
        imgs, gts, info = _extract_img_gt_info(batch)
        bsz = imgs.shape[0]
        cats = _guess_categories_for_batch(info, bsz)

        imgs = imgs.to(device, non_blocking=True)
        gts = gts.to(device, non_blocking=True)

        # forward
        pred = model(imgs)
        # 统一形状到 [B,H,W] 概率分布
        pred_p = _safe_normalize_map(pred)
        gt_p   = _safe_normalize_map(gts)

        # 逐样本算（保证输出可追踪）
        for i in range(bsz):
            cc = cc_func(pred_p[i], gt_p[i])
            kl = kl_func(pred_p[i], gt_p[i])

            # 兼容返回 torch / numpy / float
            if torch.is_tensor(cc): cc = float(cc.detach().cpu().item())
            if torch.is_tensor(kl): kl = float(kl.detach().cpu().item())

            # 防 NaN
            if not (isinstance(cc, (int, float)) and math.isfinite(cc)):
                cc = float("nan")
            if not (isinstance(kl, (int, float)) and math.isfinite(kl)):
                kl = float("nan")

            rows.append({
                "index": global_idx,
                "category": cats[i] if i < len(cats) else "unknown",
                "cc": cc,
                "kl": kl
            })

            global_idx += 1
            if args.limit and global_idx >= args.limit:
                break

        if args.limit and global_idx >= args.limit:
            break

    # 写文件
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Saved CSV: {args.out} (rows={len(rows)})")


if __name__ == "__main__":
    main()