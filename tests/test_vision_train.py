import numpy as np

from cupflip.vision.train import train_cnn


class CountingNpz(dict):
    """Giống NpzFile: mỗi lần d[key] là một lần đọc + giải nén cả mảng."""
    reads = 0

    def __getitem__(self, k):
        CountingNpz.reads += 1
        return super().__getitem__(k)


def test_dataset_arrays_read_once(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    ax = rng.normal(size=(n, 3)).astype(np.float32)
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    d = CountingNpz(images=rng.integers(0, 255, (n, 96, 96, 3), dtype=np.uint8), axis=ax,
                    pos=rng.random((n, 3)).astype(np.float32), occluded=rng.random(n) < 0.3)
    CountingNpz.reads = 0
    train_cnn(d, epochs=3, out=str(tmp_path / "c.pt"), batch=16)
    assert (tmp_path / "c.pt").exists()
    assert CountingNpz.reads <= 8  # không phụ thuộc số epoch/batch
