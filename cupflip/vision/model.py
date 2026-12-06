"""CNN nhỏ khởi tạo ngẫu nhiên: ảnh 96x96 -> (trục cốc đơn vị, vị trí cốc)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

POS_SCALE = 0.1  # vị trí cỡ 0.1 m: để đầu ra mạng cỡ ~1 cho dễ học, nhân lại khi trả về


class CupPoseCNN(nn.Module):
    def __init__(self):
        super().__init__()
        ch, convs, c_in = (32, 64, 64, 128), [], 3
        for i, c in enumerate(ch):  # mỗi lớp stride 2: 96 -> 48 -> 24 -> 12 -> 6
            convs += [nn.Conv2d(c_in, c, 5 if i == 0 else 3, stride=2, padding=2 if i == 0 else 1), nn.ReLU()]
            c_in = c
        self.conv = nn.Sequential(*convs)
        self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(128 * 6 * 6, 256), nn.ReLU(), nn.Linear(256, 6))

    def forward(self, x):
        out = self.mlp(self.conv(x))
        return F.normalize(out[:, :3], dim=1), out[:, 3:] * POS_SCALE  # trục luôn có độ dài 1


def pose_loss(axis_pred, pos_pred, axis, pos):
    # 1 - cos: phạt góc lệch của trục; MSE vị trí (mét) nhân 10 theo kế hoạch
    return (1 - (axis_pred * axis).sum(1)).mean() + 10 * F.mse_loss(pos_pred, pos)


def load_predictor(path: str):
    net = CupPoseCNN()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()

    @torch.no_grad()
    def predict(img: np.ndarray):
        x = torch.as_tensor(img, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
        axis, pos = net(x)
        return axis[0].numpy(), pos[0].numpy()

    return predict
