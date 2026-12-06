"""CupFlipEnv: kẹp hai ngón "bay" gắp và dựng cốc. Quan sát Dict: obs (actor) + priv (chỉ critic)."""
import os
from typing import Sequence

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .poses import Pose, cup_axis, sample_cup_qpos
from .reward import Progress, StepState, compute_reward

XML = os.path.join(os.path.dirname(__file__), "assets", "scene.xml")
SUBSTEPS = 25            # 25 x 2 ms = 20 Hz điều khiển
CUP_H, CUP_R = 0.10, 0.04
LIM = 0.3                # nửa kích thước vùng làm việc
FINGER_MAX = 0.05
# Vị trí các trường trong obs. Thị giác (Task 9) chỉ thay các trường về cốc.
OBS_SLICES = dict(grip_pos=slice(0, 3), yaw=slice(3, 5), pitch=slice(5, 7), finger=slice(7, 8),
                  cup_pos=slice(8, 11), cup_axis=slice(11, 14), rel=slice(14, 17), contact=slice(17, 19))


def _perp_rotate(v, ang, rng):
    """Xoay vector đơn vị v một góc ang quanh trục ngẫu nhiên vuông góc với v (Rodrigues)."""
    k = np.cross(v, rng.normal(size=3))
    k /= np.linalg.norm(k) + 1e-12
    return v * np.cos(ang) + np.cross(k, v) * np.sin(ang)  # k ⟂ v nên số hạng thứ ba bằng 0


class CupFlipEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(self, poses: Sequence[Pose] = ("lying",), xy_range=0.10, fixed_lying_yaw: float | None = None,
                 p_in_hand: float = 0.0, obs_noise: tuple[float, float] = (0.0, 0.0), max_steps=200,
                 render_mode: str | None = None):
        self.poses, self.xy_range, self.fixed_yaw = tuple(poses), xy_range, fixed_lying_yaw
        self.p_in_hand, self.obs_noise, self.max_steps, self.render_mode = p_in_hand, obs_noise, max_steps, render_mode
        m = self.model = mujoco.MjModel.from_xml_path(XML)
        d = self.data = mujoco.MjData(m)
        name = lambda t, n: mujoco.mj_name2id(m, t, n)  # noqa: E731
        J, A, G = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_GEOM
        self._cup_q = m.jnt_qposadr[name(J, "cup_free")]
        self._cup_v = m.jnt_dofadr[name(J, "cup_free")]
        self._gq = {k: m.jnt_qposadr[name(J, k)] for k in ("gx", "gy", "gz", "gyaw", "gpitch", "finger_l")}
        self._act = [name(A, a) for a in ("a_x", "a_y", "a_z", "a_yaw", "a_pitch", "a_finger")]
        self._grip_site = name(mujoco.mjtObj.mjOBJ_SITE, "grip_center")
        self._cup_body = name(mujoco.mjtObj.mjOBJ_BODY, "cup")
        self._pad_l, self._pad_r = name(G, "finger_l_pad"), name(G, "finger_r_pad")
        self._cup_geoms = set(np.flatnonzero(m.geom_bodyid == self._cup_body))
        self._lo = np.array([-LIM, -LIM, 0, -np.pi, -np.pi])
        self._hi = np.array([LIM, LIM, 0.5, np.pi, np.pi])
        inf = np.inf
        self.observation_space = spaces.Dict(dict(obs=spaces.Box(-inf, inf, (19,), np.float32),
                                                  priv=spaces.Box(-inf, inf, (12,), np.float32)))
        # Hành động = delta nhỏ cho x,y,z,yaw,pitch (chuyển động mượt, không giật) + độ mở ngón tuyệt đối.
        self.action_space = spaces.Box(-1, 1, (6,), np.float32)
        self._renderers, self._viewer = {}, None
        self.progress = Progress()

    # ---------- helpers ----------
    def _contacts(self):
        """(chạm trái, chạm phải, đối diện?). Đối diện: pháp tuyến ngón→cốc của hai ngón ngược chiều (gắp thật)."""
        n = {self._pad_l: np.zeros(3), self._pad_r: np.zeros(3)}
        hit = {self._pad_l: False, self._pad_r: False}
        for c in self.data.contact[:self.data.ncon]:
            a, b = c.geom1, c.geom2
            sign = 1.0  # frame[:3] hướng từ geom1 tới geom2
            if a in self._cup_geoms:
                a, b, sign = b, a, -1.0
            if b in self._cup_geoms and a in n:
                hit[a] = True
                n[a] += sign * c.frame[:3]
        l, r = hit[self._pad_l], hit[self._pad_r]
        opposed = False
        if l and r:
            nl, nr = n[self._pad_l], n[self._pad_r]
            opposed = float(nl @ nr) < -0.5 * np.linalg.norm(nl) * np.linalg.norm(nr)
        return l, r, opposed

    def _set_gripper(self, pos, yaw, pitch, opening):
        for k, v in zip(("gx", "gy", "gz", "gyaw", "gpitch"), (*pos, yaw, pitch)):
            self.data.qpos[self._gq[k]] = v
        self.data.qpos[self._gq["finger_l"]] = opening
        self.data.qpos[self._gq["finger_l"] + 1] = opening  # finger_r
        self.target = np.array([*pos, yaw, pitch, opening], dtype=float)
        self.data.ctrl[self._act] = self.target

    def _run(self, n):
        self.data.ctrl[self._act] = self.target
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def _unstable(self):
        d = self.data
        bad = any(w.number > 0 for w in d.warning)
        return bad or not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

    def _state(self):
        d = self.data
        q = d.qpos[self._cup_q:self._cup_q + 7]
        ax = cup_axis(q[3:])
        # điểm thấp nhất của cốc (trụ cao CUP_H, bán kính CUP_R) so với bàn
        bottom = q[2] - (CUP_H / 2 * abs(ax[2]) + CUP_R * np.sqrt(max(0.0, 1 - ax[2] ** 2)))
        cl, cr, opp = self._contacts()
        return StepState(grip_pos=d.site_xpos[self._grip_site].copy(), cup_pos=q[:3].copy(), cup_axis=ax,
                         cup_speed=float(np.linalg.norm(d.qvel[self._cup_v:self._cup_v + 3])),
                         contact_l=cl, contact_r=cr, cup_bottom_z=float(bottom), start_pose=self.start_pose,
                         is_last=self.steps >= self.max_steps, opposed=opp)

    def _obs(self, s: StepState):
        d = self.data
        cup_pos, ax = s.cup_pos.copy(), s.cup_axis.copy()
        sa, sp = self.obs_noise
        if sa > 0:  # nhiễu mô phỏng sai số mạng thị giác (để chính sách chịu được ở Task 9)
            ax = _perp_rotate(ax, self.np_random.normal(0, sa), self.np_random)
        if sp > 0:
            cup_pos = cup_pos + self.np_random.normal(0, sp, 3)
        yaw, pitch = d.qpos[self._gq["gyaw"]], d.qpos[self._gq["gpitch"]]
        obs = np.concatenate([s.grip_pos, [np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch)],
                              [2 * d.qpos[self._gq["finger_l"]]], cup_pos, ax, cup_pos - s.grip_pos,
                              [float(s.contact_l), float(s.contact_r)]])
        # priv: chỉ critic thấy (vận tốc cốc không có trong obs vì camera không đo được)
        priv = np.concatenate([d.qpos[self._cup_q + 3:self._cup_q + 7], d.qvel[self._cup_v:self._cup_v + 6],
                               [float(self.progress.lifted_once), float(s.contact_l and s.contact_r and s.opposed)]])
        f = lambda x: np.nan_to_num(np.asarray(x, np.float32), nan=0.0, posinf=1e6, neginf=-1e6)  # noqa: E731
        return dict(obs=f(obs), priv=f(priv))

    # ---------- gym API ----------
    def set_p_in_hand(self, p: float) -> None:
        self.p_in_hand = float(p)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)
        self.start_pose = self.poses[rng.integers(len(self.poses))]
        self.data.qpos[self._cup_q:self._cup_q + 7] = sample_cup_qpos(self.start_pose, rng, self.xy_range, self.fixed_yaw)
        self.steps, self.progress = 0, Progress()
        if self.start_pose != "upright" and rng.random() < self.p_in_hand:
            self._reset_in_hand()
        else:
            xy = rng.uniform(-0.15, 0.15, 2)
            self._set_gripper((*xy, rng.uniform(0.2, 0.3)), rng.uniform(-np.pi, np.pi), 0.0, FINGER_MAX)
        mujoco.mj_forward(self.model, self.data)
        s = self._state()
        return self._obs(s), {"start_pose": self.start_pose}

    def _reset_in_hand(self):
        """Trợ giúp huấn luyện: bắt đầu khi cốc đã ở trong kẹp (chỉ đặt trạng thái đầu, không điều khiển trong tập)."""
        rng, q = self.np_random, self.data.qpos[self._cup_q:self._cup_q + 7]
        ax = cup_axis(q[3:])
        # hướng đóng ngón (trục y cục bộ sau yaw) vuông góc với hình chiếu trục cốc
        yaw = np.arctan2(ax[1], ax[0]) if np.hypot(ax[0], ax[1]) > 1e-6 else rng.uniform(-np.pi, np.pi)
        self._set_gripper(q[:3], yaw, 0.0, FINGER_MAX)
        mujoco.mj_forward(self.model, self.data)
        self.target[5] = 0.0
        for _ in range(40):  # đóng ngón tới khi cả hai chạm
            self._run(10)
            if all(self._contacts()[:2]):
                break
        self._run(50)  # ổn định
        if rng.random() < 0.5:  # nâng 0.05 m
            z0 = self.target[2]
            for i in range(1, 16):
                self.target[2] = z0 + 0.05 * i / 15
                self._run(10)
            self._run(50)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.target[:3] += a[:3] * 0.02
        self.target[3:5] += a[3:5] * 0.1
        self.target[:5] = np.clip(self.target[:5], self._lo, self._hi)
        self.target[5] = (a[5] + 1) / 2 * FINGER_MAX
        self._run(SUBSTEPS)
        self.steps += 1
        s = self._state()
        if self._unstable():  # mô phỏng nổ: kết thúc sạch với phạt thay vì làm sập huấn luyện
            return self._obs(s), -10.0, True, False, dict(success=False, is_success=False, start_pose=self.start_pose)
        r, self.progress, success = compute_reward(s, self.progress)
        out = abs(s.cup_pos[0]) > LIM or abs(s.cup_pos[1]) > LIM or s.cup_pos[2] < -0.05
        if out and not success:
            r = -10.0
        term = success or out
        trunc = (not term) and self.steps >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return self._obs(s), r, term, trunc, dict(success=success, is_success=success, start_pose=self.start_pose)

    def _renderer(self, size):
        if size not in self._renderers:
            self._renderers[size] = mujoco.Renderer(self.model, size, size)
        return self._renderers[size]

    def render_camera(self, size: int = 96) -> np.ndarray:
        rd = self._renderer(size)
        rd.update_scene(self.data, camera="cam_main")
        return rd.render().copy()

    def render(self):
        if self.render_mode == "rgb_array":
            return self.render_camera(480)
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
