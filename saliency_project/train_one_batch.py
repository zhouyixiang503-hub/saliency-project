import torch
from torch.utils.data import DataLoader
from dataset import SaliencyDataset
from model import MiniUNet

def collate_keep_infos(batch):
    imgs, gts, infos = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    gts = torch.stack(gts, dim=0)
    return imgs, gts, list(infos)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

ds = SaliencyDataset(root="3-Saliency-TrainSet", size_hw=(256, 256))
loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0, collate_fn=collate_keep_infos)

model = MiniUNet(base=32).to(device)
crit = torch.nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

imgs, gts, infos = next(iter(loader))
imgs, gts = imgs.to(device), gts.to(device)

model.train()
pred = model(imgs)
loss = crit(pred, gts)

opt.zero_grad()
loss.backward()
opt.step()

print("device:", device)
print("imgs:", imgs.shape, imgs.dtype)
print("gts:", gts.shape, gts.dtype)
print("pred:", pred.shape, pred.min().item(), pred.max().item())
print("loss:", loss.item())
print("categories:", [d["category"] for d in infos])