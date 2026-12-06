"""Sinh dữ liệu ảnh có nhãn từ MuJoCo: ảnh cam_main -> trục cốc, vị trí cốc, cờ bị che."""
import mujoco
import numpy as np

from ..env import CupFlipEnv

HIDE = 3  # nhóm geom ẩn mặc định trong MjvOption: dùng để "tàng hình" kẹp khi đo che khuất


class _Labeler:
    """Render ảnh RGB + đo tỉ lệ cốc nhìn thấy khi có / không có kẹp (segmentation) để gắn cờ `occluded`."""

    def __init__(self, env: CupFlipEnv, size: int):
        self.env, self.size, m = env, size, env.model
        self.seg = mujoco.Renderer(m, size, size)
        self.seg.enable_segmentation_rendering()
        body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        root = body("b_x")
        # mọi geom thuộc cây con của kẹp (b_x ... ngón)
        self.grip_geoms = [g for g in range(m.ngeom) if self._under(m, m.geom_bodyid[g], root)]
        self.orig_group = m.geom_group[self.grip_geoms].copy()
        self.cup_geoms = set(env._cup_geoms)
        self.opt_with = mujoco.MjvOption()
        self.opt_with.geomgroup[HIDE] = 1
        self.opt_hidden = mujoco.MjvOption()

    @staticmethod
    def _under(m, b, root):
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False

    def _cup_pixels(self, hide):
        m = self.env.model
        m.geom_group[self.grip_geoms] = HIDE
        self.seg.update_scene(self.env.data, camera="cam_main", scene_option=self.opt_hidden if hide else self.opt_with)
        s = self.seg.render()
        m.geom_group[self.grip_geoms] = self.orig_group
        ids = s[..., 0][s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM]
        return int(np.isin(ids, list(self.cup_geoms)).sum())

    def occluded(self):
        full = self._cup_pixels(hide=True)
        if full == 0:
            return False
        return self._cup_pixels(hide=False) / full < 0.5


def _randomize_look(env, rng):
    m = env.model
    mat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "table")
    m.mat_rgba[mat, :3] = rng.uniform(0.7, 1.3, 3).clip(0, 1)
    m.light_dir[0] = np.array([-0.2, 0, -1]) + rng.normal(0, 0.15, 3) * [1, 1, 0.2]


def generate(n_static: int, n_rollout: int, policy_path: str | None, out: str, size=96, seed=0) -> None:
    rng = np.random.default_rng(seed)
    env = CupFlipEnv(poses=("lying", "inverted", "upright"), p_in_hand=0.3, max_steps=100)
    lab = _Labeler(env, size)
    rec = dict(images=[], axis=[], pos=[], occluded=[], source=[])

    def snap(src):
        _randomize_look(env, rng)
        s = env._state()
        rec["images"].append(env.render_camera(size))
        rec["axis"].append(s.cup_axis)
        rec["pos"].append(s.cup_pos)
        rec["occluded"].append(lab.occluded())
        rec["source"].append(src)

    # (0) cốc ngẫu nhiên trên bàn, kẹp ở vị trí ngẫu nhiên phía trên
    for i in range(n_static):
        env.reset(seed=int(rng.integers(2**31)))
        env._set_gripper((*rng.uniform(-0.25, 0.25, 2), rng.uniform(0.1, 0.5)), rng.uniform(-np.pi, np.pi),
                         rng.uniform(-np.pi, np.pi), rng.uniform(0, 0.05))
        mujoco.mj_forward(env.model, env.data)
        snap(0)

    # (1) ảnh trong lúc chạy chính sách (+ nhiễu hành động): có cảnh kẹp che cốc, cốc nghiêng/lơ lửng
    model = None
    if policy_path:
        from stable_baselines3 import SAC
        model = SAC.load(policy_path, device="cpu")
    n, t = 0, 0
    o, _ = env.reset(seed=int(rng.integers(2**31)))
    while n < n_rollout:
        a = model.predict(o, deterministic=True)[0] if model else rng.uniform(-1, 1, 6)
        o, _, term, trunc, _ = env.step(np.clip(a + rng.normal(0, 0.3, 6), -1, 1))
        t += 1
        if t % 3 == 0:
            snap(1)
            n += 1
        if term or trunc:
            o, _ = env.reset()
    np.savez_compressed(out, images=np.array(rec["images"], np.uint8), axis=np.array(rec["axis"], np.float32),
                        pos=np.array(rec["pos"], np.float32), occluded=np.array(rec["occluded"], bool),
                        source=np.array(rec["source"], np.int8))
