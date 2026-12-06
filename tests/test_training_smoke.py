import json
import subprocess
import sys

import numpy as np
import torch
from stable_baselines3 import SAC

from cupflip.env import CupFlipEnv
from cupflip.policy import AsymSACPolicy


def small_model():
    env = CupFlipEnv()
    return env, SAC(AsymSACPolicy, env, policy_kwargs=dict(share_features_extractor=False, net_arch=[32, 32]), seed=0)


def batch(env, priv_scale):
    o, _ = env.reset(seed=0)
    o = {k: torch.as_tensor(v, dtype=torch.float32)[None] for k, v in o.items()}
    o["priv"] = o["priv"] * priv_scale + priv_scale
    return o


def test_actor_ignores_priv():
    env, m = small_model()
    a1 = m.policy.actor(batch(env, 1.0), deterministic=True)
    a2 = m.policy.actor(batch(env, 7.0), deterministic=True)
    assert torch.equal(a1, a2)


def test_critic_uses_priv():
    env, m = small_model()
    act = torch.zeros(1, 6)
    q1 = m.policy.critic(batch(env, 1.0), act)[0]
    q2 = m.policy.critic(batch(env, 7.0), act)[0]
    assert not torch.allclose(q1, q2)


def run(*args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, check=True)


def test_train_and_eval_smoke(tmp_path):
    out = tmp_path / "s1"
    run("scripts/train_policy.py", "--stage", "1", "--steps", "3000", "--n-envs", "2", "--out", str(out),
        "--learning-starts", "500")
    assert (out / "final.zip").exists()
    r = run("scripts/eval_policy.py", str(out / "final.zip"), "--episodes", "3", "--poses", "lying")
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert {"lying", "overall"} <= res.keys()


def test_eval_vision_video_smoke(tmp_path):
    """--vision cùng --video: render_camera phải gọi qua env.unwrapped (wrapper không chuyển tiếp thuộc tính)."""
    from cupflip.vision.model import CupPoseCNN
    out = tmp_path / "s1"
    run("scripts/train_policy.py", "--stage", "1", "--steps", "600", "--n-envs", "1", "--out", str(out), "--learning-starts", "300")
    torch.save(CupPoseCNN().state_dict(), tmp_path / "c.pt")
    run("scripts/eval_policy.py", str(out / "final.zip"), "--episodes", "1", "--poses", "lying",
        "--vision", str(tmp_path / "c.pt"), "--video", str(tmp_path / "v.mp4"))
    assert (tmp_path / "v.mp4").exists()
