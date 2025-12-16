# metric.py
import torch

EPS = 1e-8

def _to_prob_map(x: torch.Tensor) -> torch.Tensor:
    """
    把任意张量变成“每张图像的概率分布”：
    - 支持 [B,1,H,W], [B,H,W], [1,H,W], [H,W]
    - 归一化到 sum=1
    """
    if not torch.is_tensor(x):
        x = torch.tensor(x)
    x = x.float()

    # 统一到 [B, H, W]
    if x.dim() == 2:
        x = x.unsqueeze(0)
    elif x.dim() == 3:
        pass
    elif x.dim() == 4:
        x = x[:, 0, :, :]
    else:
        raise ValueError(f"Unsupported tensor shape: {tuple(x.shape)}")

    x = torch.clamp(x, min=0.0)
    s = x.flatten(1).sum(dim=1, keepdim=True) + EPS
    x = x / s.view(-1, 1, 1)
    return x

def CC(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Pearson correlation coefficient per-image, then mean over batch.
    返回：标量 tensor
    """
    p = _to_prob_map(pred).flatten(1)
    g = _to_prob_map(gt).flatten(1)

    p = p - p.mean(dim=1, keepdim=True)
    g = g - g.mean(dim=1, keepdim=True)

    num = (p * g).sum(dim=1)
    den = torch.sqrt((p * p).sum(dim=1) + EPS) * torch.sqrt((g * g).sum(dim=1) + EPS)
    cc = num / (den + EPS)
    return cc.mean()

def KL(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    KL(gt || pred) per-image, then mean.
    返回：标量 tensor
    """
    p = _to_prob_map(pred)
    g = _to_prob_map(gt)

    # KL(g||p) = sum g * log(g/p)
    kl = (g * (torch.log(g + EPS) - torch.log(p + EPS))).flatten(1).sum(dim=1)
    return kl.mean()