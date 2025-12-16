import os
import time
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from dataset import SaliencyDataset
from model import MiniUNet


def collate_keep_infos(batch):
    imgs, gts, infos = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    gts = torch.stack(gts, dim=0)
    return imgs, gts, list(infos)


def save_vis(out_path, img, gt, pred, title=""):
    """
    img: [3,H,W] 0~1
    gt/pred: [1,H,W] 0~1
    """
    img = img.detach().cpu()
    gt = gt.detach().cpu()
    pred = pred.detach().cpu()

    fig = plt.figure()
    plt.suptitle(title)

    ax1 = plt.subplot(1, 3, 1)
    ax1.imshow(img.permute(1, 2, 0).clamp(0, 1))
    ax1.set_title("Input")
    ax1.axis("off")

    ax2 = plt.subplot(1, 3, 2)
    ax2.imshow(gt[0], cmap="hot", vmin=0, vmax=1)
    ax2.set_title("GT")
    ax2.axis("off")

    ax3 = plt.subplot(1, 3, 3)
    ax3.imshow(pred[0], cmap="hot", vmin=0, vmax=1)
    ax3.set_title("Pred")
    ax3.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    # ===== 数据 =====
    train_ds = SaliencyDataset(root="3-Saliency-TrainSet", size_hw=(256, 256))
    train_loader = DataLoader(
        train_ds,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_keep_infos
    )

    # ===== 模型/优化 =====
    model = MiniUNet(base=32).to(device)
    crit = torch.nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ===== 输出目录 =====
    os.makedirs("runs", exist_ok=True)
    os.makedirs("ckpt", exist_ok=True)

    best_loss = float("inf")
    global_step = 0

    epochs = 3  # 先跑3个epoch确认流程，后面你想加到10/20都行

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()

        for imgs, gts, infos in train_loader:
            imgs, gts = imgs.to(device), gts.to(device)

            pred = model(imgs)
            loss = crit(pred, gts)

            opt.zero_grad()
            loss.backward()
            opt.step()

            global_step += 1

            if global_step % 50 == 0:
                print(f"epoch {epoch} step {global_step} loss {loss.item():.6f}")

                # 保存一张可视化对比图（取batch第一张）
                out_path = f"runs/e{epoch}_s{global_step}.png"
                title = f"e{epoch} s{global_step} loss={loss.item():.4f} cat={infos[0]['category']}"
                save_vis(out_path, imgs[0], gts[0], pred[0], title=title)

            # 保存 best ckpt（用当前 batch loss 做个简单版本）
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model.state_dict(), "ckpt/best.pth")

        print(f"Epoch {epoch} done. time={time.time()-t0:.1f}s best_loss={best_loss:.6f}")

    print("Training finished. Best saved to ckpt/best.pth")
    print("Visual samples in runs/")


if __name__ == "__main__":
    main()