"""Hàm thưởng thuần (không phụ thuộc MuJoCo) để dễ test và chỉnh trọng số."""
from dataclasses import dataclass, replace

import numpy as np

COS_UPRIGHT = np.cos(np.radians(15))
STABLE_N = 10


@dataclass
class StepState:
    grip_pos: np.ndarray
    cup_pos: np.ndarray
    cup_axis: np.ndarray
    cup_speed: float
    contact_l: bool
    contact_r: bool
    cup_bottom_z: float  # điểm thấp nhất của cốc so với bàn (không phải tâm)
    start_pose: str


@dataclass
class Progress:
    lifted_once: bool = False
    stable_steps: int = 0


def compute_reward(s: StepState, p: Progress) -> tuple[float, Progress, bool]:
    grasped = bool(s.contact_l and s.contact_r)
    # "Nhấc" chỉ tính khi cả hai ngón đang kẹp: hất cốc lên không trung không bật cờ này.
    lifted = p.lifted_once or (grasped and s.cup_bottom_z > 0.02)

    r = -0.01                                                 # phạt thời gian: thúc đẩy làm nhanh
    r += 0.5 * (1 - np.tanh(5 * np.linalg.norm(s.grip_pos - s.cup_pos)))  # reach: dày, dẫn đường
    if grasped:
        r += 0.5                                              # grasp
        r += 1.0 * min(s.cup_bottom_z, 0.05) / 0.05           # lift
    if grasped or lifted:
        # Thưởng độ thẳng CHỈ khi đã kẹp/nhấc, để không học mẹo đẩy/lăn cốc cho đứng lên.
        r += 2.0 * (s.cup_axis[2] + 1) / 2

    stable = (s.cup_axis[2] > COS_UPRIGHT and 0.045 <= s.cup_pos[2] <= 0.055
              and not (s.contact_l or s.contact_r) and s.cup_speed < 0.05)
    n = p.stable_steps + 1 if stable else 0
    success = n >= STABLE_N and (lifted or s.start_pose == "upright")
    if success:
        r += 50.0
    return float(r), replace(p, lifted_once=lifted, stable_steps=n), success
