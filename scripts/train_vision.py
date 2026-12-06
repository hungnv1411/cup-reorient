"""Huấn luyện CupPoseCNN có giám sát trên ảnh mô phỏng; báo sai số trên tập test, tách theo ảnh bị che."""
import argparse
import os

import numpy as np
import torch

from cupflip.vision.model import CupPoseCNN, pose_loss


def tens(d, idx):
    return (torch.as_tensor(d["images"][idx]).permute(0, 3, 1, 2).float() / 255, torch.as_tensor(d["axis"][idx]),
            torch.as_tensor(d["pos"][idx]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cup_images.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="runs/vision/cnn.pt")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    torch.manual_seed(0)
    d = np.load(a.data)
    perm = np.random.default_rng(0).permutation(len(d["images"]))
    n_test = len(perm) // 10
    test_idx, train_idx = np.sort(perm[:n_test]), perm[n_test:]
    net, opt = CupPoseCNN(), None
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(a.epochs):
        net.train()
        np.random.default_rng(ep).shuffle(train_idx)
        tot = 0.0
        for i in range(0, len(train_idx), a.batch):
            x, ax, pos = tens(d, np.sort(train_idx[i:i + a.batch]))
            x = (x * torch.empty(len(x), 1, 1, 1).uniform_(0.8, 1.2)).clamp(0, 1)  # augment: độ sáng
            loss = pose_loss(*net(x), ax, pos)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        print(f"epoch {ep + 1}/{a.epochs} train loss {tot / len(train_idx):.4f}", flush=True)
    net.eval()
    with torch.no_grad():
        x, ax, pos = tens(d, test_idx)
        pa, pp = net(x)
    ang = torch.rad2deg(torch.acos((pa * ax).sum(1).clamp(-1, 1))).numpy()
    err = ((pp - pos).norm(dim=1) * 100).numpy()
    occ = d["occluded"][test_idx]
    for name, m in (("không bị che", ~occ), ("bị che", occ), ("tất cả", np.ones_like(occ))):
        if m.any():
            print(f"{name:13s} n={m.sum():5d}  median góc {np.median(ang[m]):.2f}°  median vị trí {np.median(err[m]):.2f} cm")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    main()
