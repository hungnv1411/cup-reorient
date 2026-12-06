import numpy as np

from cupflip.vision.data import generate


def test_generate_small(tmp_path):
    out = tmp_path / "d.npz"
    generate(20, 20, None, str(out), seed=0)
    d = np.load(out)
    assert d["images"].shape == (40, 96, 96, 3) and d["images"].dtype == np.uint8
    assert d["axis"].shape == (40, 3) and d["pos"].shape == (40, 3)
    assert d["occluded"].shape == (40,) and d["occluded"].dtype == bool
    assert d["source"].tolist() == [0] * 20 + [1] * 20
    assert np.abs(np.linalg.norm(d["axis"], axis=1) - 1).max() < 1e-5
    assert all(im.std() > 1 for im in d["images"])  # no blank images
    assert d["images"][:20].std(axis=0).mean() > 1  # samples differ
