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
    is_last: bool = False   # bước cuối của tập (để xét 'đứng sẵn không bị đổ')
    opposed: bool = True    # hai ngón chạm từ hai phía đối diện (pháp tuyến ngược chiều)


@dataclass
class Progress:
    lifted_once: bool = False
    stable_steps: int = 0
    toppled: bool = False   # cốc đứng sẵn từng bị nghiêng quá 15°


def compute_reward(s: StepState, p: Progress) -> tuple[float, Progress, bool]:
    # Gắp thật = cả hai ngón chạm VÀ từ hai phía đối diện: ấn từ trên hay móc trong miệng cốc không tính.
    grasped = bool(s.contact_l and s.contact_r and s.opposed)
    # "Nhấc" chỉ tính khi đang gắp thật: hất cốc lên không trung không bật cờ này.
    lifted = p.lifted_once or (grasped and s.cup_bottom_z > 0.02)
    upright = s.cup_axis[2] > COS_UPRIGHT
    released = not (s.contact_l or s.contact_r)

    # Cỡ thưởng được chọn để ĐƯỜNG THÀNH CÔNG có tổng chiết khấu (γ=0.98) lớn hơn "giữ cốc trên không mãi mãi":
    # giữ thẳng ~2.24/bước (≈112 chiết khấu) < nhả + đứng yên (~2.5/bước) + thưởng thành công 200.
    r = -0.01                                                 # phạt thời gian: thúc đẩy làm nhanh
    r += 0.5 * (1 - np.tanh(5 * np.linalg.norm(s.grip_pos - s.cup_pos)))  # reach: dày, dẫn đường
    if grasped:
        r += 0.25                                             # grasp
        r += 0.5 * min(s.cup_bottom_z, 0.05) / 0.05           # lift
    if grasped or lifted:
        # Thưởng độ thẳng CHỈ khi đã kẹp/nhấc, để không học mẹo đẩy/lăn cốc cho đứng lên.
        r += 1.0 * (s.cup_axis[2] + 1) / 2
    if lifted and upright and released:
        r += 1.5                                              # nhả cốc đã dựng thẳng: tốt hơn giữ mãi

    toppled = p.toppled or (s.start_pose == "upright" and not upright)
    stable = (upright and 0.045 <= s.cup_pos[2] <= 0.055 and not (s.contact_l or s.contact_r)
              and s.cup_speed < 0.05)
    n = p.stable_steps + 1 if stable else 0
    if s.start_pose == "upright" and not lifted:
        # Đứng sẵn: chỉ cần không bị đổ, xét ở CUỐI tập (nếu không, 10 bước đầu đã "thành công" mà chưa làm gì).
        success = s.is_last and stable and not toppled
    else:
        success = n >= STABLE_N and lifted
    if success:
        r += 200.0
    return float(r), replace(p, lifted_once=lifted, stable_steps=n, toppled=toppled), success
