import os

import mujoco
import numpy as np

XML = os.path.join(os.path.dirname(__file__), "..", "cupflip", "assets", "scene.xml")


def load():
    m = mujoco.MjModel.from_xml_path(XML)
    return m, mujoco.MjData(m)


def jq(m, name):  # qpos address of a joint
    return m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]


def act(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)


def place(m, d, cup_qpos, grip=None):
    """Cup at cup_qpos (7), gripper parked high and open (or at `grip` dict of joint->value)."""
    mujoco.mj_resetData(m, d)
    d.qpos[jq(m, "cup_free"):jq(m, "cup_free") + 7] = cup_qpos
    g = {"gx": -0.25, "gy": 0.0, "gz": 0.4, "gyaw": 0.0, "gpitch": 0.0, "finger_l": 0.05, "finger_r": 0.05}
    g.update(grip or {})
    for k, v in g.items():
        d.qpos[jq(m, k)] = v
    for a, k in [("a_x", "gx"), ("a_y", "gy"), ("a_z", "gz"), ("a_yaw", "gyaw"), ("a_pitch", "gpitch")]:
        d.ctrl[act(m, a)] = g[k]
    d.ctrl[act(m, "a_finger")] = g["finger_l"]
    mujoco.mj_forward(m, d)


def cup_id(m):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")


def test_scene_loads():
    m, _ = load()
    assert m.opt.timestep == 0.002
    assert abs(m.body_subtreemass[cup_id(m)] - 0.2) < 1e-6


def test_cup_rests_upright_lying_inverted():
    m, d = load()
    s = np.sqrt(0.5)
    cases = {
        "upright": ([0, 0, 0.052, 1, 0, 0, 0], 0.05),
        "inverted": ([0, 0, 0.052, 0, 1, 0, 0], 0.05),
        "lying": ([0, 0, 0.045, s, 0, s, 0], 0.04),
    }
    for name, (q, zc) in cases.items():
        place(m, d, q)
        for _ in range(1000):
            mujoco.mj_step(m, d)
        a = jq(m, "cup_free")
        v = np.linalg.norm(d.qvel[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")]:][:3])
        assert v < 1e-2, name
        assert abs(d.qpos[a + 2] - zc) < 0.005, (name, d.qpos[a + 2])


def test_actuators_track_targets():
    m, d = load()
    place(m, d, [0.2, 0.2, 0.05, 1, 0, 0, 0])
    d.ctrl[act(m, "a_x")] = 0.1
    d.ctrl[act(m, "a_z")] = 0.2
    d.ctrl[act(m, "a_yaw")] = 1.0
    d.ctrl[act(m, "a_pitch")] = 1.5
    for _ in range(1000):
        mujoco.mj_step(m, d)
    for j, t in [("gx", 0.1), ("gz", 0.2), ("gyaw", 1.0), ("gpitch", 1.5)]:
        assert abs(d.qpos[jq(m, j)] - t) < 0.01, j


def test_squeeze_holds_cup():
    m, d = load()
    s = np.sqrt(0.5)
    # cup lying along world x; fingers point down and close along y, across the cup diameter
    place(m, d, [0, 0, 0.041, s, 0, s, 0], grip=dict(gx=0, gz=0.04))
    for _ in range(500):
        mujoco.mj_step(m, d)
    d.ctrl[act(m, "a_finger")] = 0.0
    for _ in range(500):
        mujoco.mj_step(m, d)
    peak = 0.0
    for i in range(1000):  # 2 s ramp of the lift target 0.04 -> 0.15
        d.ctrl[act(m, "a_z")] = 0.04 + 0.11 * (i + 1) / 1000
        mujoco.mj_step(m, d)
        peak = max(peak, np.linalg.norm(d.cvel[cup_id(m)][3:]))
    a = jq(m, "cup_free")
    assert np.isfinite(d.qpos).all()
    assert d.qpos[a + 2] > 0.12
    assert peak < 0.5


def test_sampled_poses_stay_put():
    """Tư thế từ poses.py đã ở đúng độ cao nghỉ: cốc không dịch lên/xuống khi thả (bắt lỗi thành cốc xoay sai)."""
    from cupflip.poses import sample_cup_qpos
    m, d = load()
    rng = np.random.default_rng(0)
    for pose in ("upright", "lying", "inverted"):
        for _ in range(5):
            q = sample_cup_qpos(pose, rng)
            place(m, d, q)
            for _ in range(500):
                mujoco.mj_step(m, d)
            assert abs(d.qpos[2] - q[2]) < 0.001, pose
