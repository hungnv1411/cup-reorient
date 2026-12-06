"""Huấn luyện CupPoseCNN có giám sát; báo sai số trên tập test, tách theo ảnh bị che."""
import os

import numpy as np
import torch

from .model import CupPoseCNN, pose_loss


def tens(images, axis, pos, idx):
    return (torch.as_tensor(images[idx]).permute(0, 3, 1, 2).float() / 255, torch.as_tensor(axis[idx]),
            torch.as_tensor(pos[idx]))


def train_cnn(data, epochs: int, out: str, batch: int = 128):
    torch.manual_seed(0)
    # NpzFile giải nén cả mảng mỗi lần d[key]: đọc MỘT lần rồi dùng lại
    images, axis, pos, occluded = (data[k] for k in ("images", "axis", "pos", "occluded"))
    perm = np.random.default_rng(0).permutation(len(images))
    n_test = max(len(perm) // 10, 1)
    test_idx, train_idx = np.sort(perm[:n_test]), perm[n_test:]
    net = CupPoseCNN()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(epochs):
        net.train()
        np.random.default_rng(ep).shuffle(train_idx)
        tot = 0.0
        for i in range(0, len(train_idx), batch):
            x, ax, p = tens(images, axis, pos, np.sort(train_idx[i:i + batch]))
            x = (x * torch.empty(len(x), 1, 1, 1).uniform_(0.8, 1.2)).clamp(0, 1)  # augment: độ sáng
            loss = pose_loss(*net(x), ax, p)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        print(f"epoch {ep + 1}/{epochs} train loss {tot / len(train_idx):.4f}", flush=True)
    net.eval()
    with torch.no_grad():
        x, ax, p = tens(images, axis, pos, test_idx)
        pa, pp = net(x)
    ang = torch.rad2deg(torch.acos((pa * ax).sum(1).clamp(-1, 1))).numpy()
    err = ((pp - p).norm(dim=1) * 100).numpy()
    occ = occluded[test_idx]
    for name, m in (("không bị che", ~occ), ("bị che", occ), ("tất cả", np.ones_like(occ))):
        if m.any():
            print(f"{name:13s} n={m.sum():5d}  median góc {np.median(ang[m]):.2f}°  median vị trí {np.median(err[m]):.2f} cm")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save(net.state_dict(), out)
