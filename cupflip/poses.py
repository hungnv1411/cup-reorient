"""Lấy mẫu tư thế ban đầu của cốc. Quaternion theo thứ tự wxyz (chuẩn MuJoCo)."""
from typing import Literal

import numpy as np

Pose = Literal["upright", "lying", "inverted"]
REST_Z = {"upright": 0.05, "inverted": 0.05, "lying": 0.04}  # độ cao tâm cốc khi nằm yên


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def _qaxis(axis, ang):
    return np.array([np.cos(ang / 2), *(np.sin(ang / 2) * np.asarray(axis, float))])


def cup_axis(quat_wxyz: np.ndarray) -> np.ndarray:
    """Trục +z cục bộ của cốc (đáy -> miệng) trong hệ thế giới."""
    w, x, y, z = quat_wxyz
    return np.array([2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)])


def sample_cup_qpos(pose: Pose, rng: np.random.Generator, xy_range: float = 0.10,
                    fixed_lying_yaw: float | None = None) -> np.ndarray:
    """qpos tự do của cốc (pos 3 + quat 4), tâm cốc ở đúng độ cao nghỉ để không rơi/nảy lúc đầu."""
    yaw = rng.uniform(-np.pi, np.pi)
    if pose == "upright":
        q = np.array([1.0, 0, 0, 0])
    elif pose == "inverted":
        q = _qaxis((1, 0, 0), np.pi)
    else:
        if fixed_lying_yaw is not None:
            yaw = fixed_lying_yaw
        # xoay quanh trục cốc một bội của 2π/16 để một mặt thành nằm sát bàn (cốc 16 cạnh)
        roll = _qaxis((0, 0, 1), rng.integers(16) * 2 * np.pi / 16)
        q = _qmul(_qaxis((0, 1, 0), np.pi / 2), roll)  # trục cốc nằm ngang theo +x
    q = _qmul(_qaxis((0, 0, 1), yaw), q)
    xy = rng.uniform(-xy_range, xy_range, 2)
    return np.array([*xy, REST_Z[pose], *q])
