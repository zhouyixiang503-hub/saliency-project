import os
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from dataset import SaliencyDataset
from model import MiniUNet
import metric


# =====================
# 配置区（只改这里）
# =====================
TEST_DIR = "3-Saliency-TestSet"
CKPT_PATH = "ckpt/best.pth"
BATCH_SIZE = 4
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# =====================
# 工具函数
# =====================
def safe_get_category(infos, i):
    """
    极端鲁棒版 category 读取：
    - infos 是 list[dict]
    - infos 是 dict[list]
    - infos 是 None
    - infos 没有 category
    """
    if infos is None:
        return "Unknown"

    # dict of lists（最常见，PyTorch 默认 collate）
    if isinstance(infos, dict):
        if "category" in infos and len(infos["category"]) > i:
            return infos["category"][i]
        return "Unknown"

    # list of dicts
    if isinstance(infos, (list, tuple)):
        if i < len(infos) and isinstance(infos[i], dict):
            return infos[i].get("category", "Unknown")
        return "Unknown"

    return "Unknown"


def safe_tensor(x):
    """确保 tensor 在 CPU 且是 float"""
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu()
    raise TypeError(f"Expected Tensor, got {type(x)}")


# =====================
# 主评估逻辑
# =====================
@torch.no_grad()
def evaluate():
    print(f"device: {DEVICE}")

    # Dataset / Loader
    ds = SaliencyDataset(TEST_DIR)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Eval set size: {len(ds)}")

    # Model
    model = MiniUNet().to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    model.eval()

    # Metrics
    CC = metric.CC
    KL = metric.KL
    print("Using metrics: CC=CC, KL=KL")

    # 收集器
    total_cc = []
    total_kl = []
    by_cat = defaultdict(lambda: {"cc": [], "kl": []})

    # =====================
    # Loop
    # =====================
    for batch in dl:
        # 兼容 batch 长度
        if len(batch) == 3:
            imgs, gts, infos = batch
        elif len(batch) == 2:
            imgs, gts = batch
            infos = None
        else:
            raise RuntimeError(f"Unexpected batch format: len={len(batch)}")

        imgs = imgs.to(DEVICE)
        gts = gts.to(DEVICE)

        preds = model(imgs)

        # 遍历 batch 内样本
        for i in range(preds.size(0)):
            pred = safe_tensor(preds[i])
            gt = safe_tensor(gts[i])

            cc = float(CC(pred, gt))
            kl = float(KL(pred, gt))

            total_cc.append(cc)
            total_kl.append(kl)

            cat = safe_get_category(infos, i)
            by_cat[cat]["cc"].append(cc)
            by_cat[cat]["kl"].append(kl)

    # =====================
    # 汇总输出
    # =====================
    print("\n=== Overall ===")
    print(f"CC mean: {sum(total_cc) / len(total_cc):.6f}")
    print(f"KL mean: {sum(total_kl) / len(total_kl):.6f}")
    print(f"Count: {len(total_cc)}")

    print("\n=== By Category (sorted by count desc) ===")
    for cat, v in sorted(by_cat.items(), key=lambda x: -len(x[1]["cc"])):
        n = len(v["cc"])
        cc_m = sum(v["cc"]) / n
        kl_m = sum(v["kl"]) / n
        print(f"{cat:<16} n={n:3d}  CC={cc_m:.6f}  KL={kl_m:.6f}")


# =====================
# Entry
# =====================
if __name__ == "__main__":
    evaluate()