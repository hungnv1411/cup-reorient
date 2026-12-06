"""Huấn luyện CNN đoán tư thế cốc từ ảnh (logic ở cupflip/vision/train.py)."""
import argparse

import numpy as np

from cupflip.vision.train import train_cnn

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/cup_images.npz")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--out", default="runs/vision/cnn.pt")
ap.add_argument("--batch", type=int, default=128)
a = ap.parse_args()
train_cnn(np.load(a.data), a.epochs, a.out, a.batch)
