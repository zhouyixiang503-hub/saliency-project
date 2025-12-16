from torch.utils.data import DataLoader
from dataset import SaliencyDataset

def collate_keep_infos(batch):
    imgs, gts, infos = zip(*batch)  # tuple of length B
    # imgs/gts 是 tensor，infos 是 dict
    import torch
    imgs = torch.stack(imgs, dim=0)  # [B,3,H,W]
    gts = torch.stack(gts, dim=0)    # [B,1,H,W]
    infos = list(infos)             # 保持 list[dict]
    return imgs, gts, infos

ds = SaliencyDataset(root="3-Saliency-TrainSet", size_hw=(256, 256))
print("Dataset size:", len(ds))

img, gt, info = ds[0]
print("One sample shapes:", img.shape, gt.shape)
print("One sample info:", info)

loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0, collate_fn=collate_keep_infos)
imgs, gts, infos = next(iter(loader))
print("Batch shapes:", imgs.shape, gts.shape)
print("First batch categories:", [d["category"] for d in infos])