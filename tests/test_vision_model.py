import numpy as np
import torch

from cupflip.vision.model import CupPoseCNN, load_predictor, pose_loss


def test_predict_returns_unit_axis(tmp_path):
    torch.manual_seed(0)
    net = CupPoseCNN()
    torch.save(net.state_dict(), tmp_path / "m.pt")
    predict = load_predictor(str(tmp_path / "m.pt"))
    rng = np.random.default_rng(0)
    for img in (rng.integers(0, 256, (96, 96, 3), dtype=np.uint8), np.zeros((96, 96, 3), np.uint8)):
        axis, pos = predict(img)
        assert axis.shape == (3,) and pos.shape == (3,)
        assert abs(np.linalg.norm(axis) - 1) < 1e-5 and np.isfinite(pos).all()


def test_overfits_tiny_batch():
    torch.manual_seed(0)
    x = torch.rand(32, 3, 96, 96)
    axis = torch.nn.functional.normalize(torch.randn(32, 3), dim=1)
    pos = torch.rand(32, 3) * 0.2
    net = CupPoseCNN()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    losses = []
    for _ in range(200):
        loss = pose_loss(*net(x), axis, pos)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]
