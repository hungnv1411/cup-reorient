import numpy as np

from cupflip.reward import Progress, StepState, compute_reward

UP = np.array([0, 0, 1.0])


def state(**kw):
    d = dict(grip_pos=np.array([0, 0, 0.3]), cup_pos=np.array([0, 0, 0.05]), cup_axis=UP, cup_speed=0.0,
             contact_l=False, contact_r=False, cup_bottom_z=0.0, start_pose="lying")
    d.update(kw)
    return StepState(**d)


def test_toss_does_not_count_as_lift():
    _, p, _ = compute_reward(state(cup_bottom_z=0.1, contact_l=False, contact_r=True, cup_axis=-UP), Progress())
    assert not p.lifted_once
    _, p, _ = compute_reward(state(cup_bottom_z=0.1, contact_l=True, contact_r=True), Progress())
    assert p.lifted_once


def test_upright_bonus_gated():
    r_up, _, ok = compute_reward(state(), Progress())
    r_down, _, _ = compute_reward(state(cup_axis=-UP), Progress())
    assert r_up == r_down and not ok  # no upright term before grasp/lift
    r_g_up, _, _ = compute_reward(state(contact_l=True, contact_r=True), Progress())
    r_g_down, _, _ = compute_reward(state(contact_l=True, contact_r=True, cup_axis=-UP), Progress())
    assert r_g_up - r_g_down == 2.0


def run_stable(start_pose, lifted, n):
    p = Progress(lifted_once=lifted)
    out = []
    for _ in range(n):
        _, p, ok = compute_reward(state(start_pose=start_pose), p)
        out.append(ok)
    return out


def test_success_after_lift_and_stable():
    out = run_stable("lying", True, 10)
    assert out == [False] * 9 + [True]


def test_no_success_without_lift():
    assert not any(run_stable("lying", False, 20))


def test_upright_start_needs_no_lift():
    assert run_stable("upright", False, 10)[-1]


def test_unstable_resets_counter():
    p = Progress(lifted_once=True)
    for _ in range(5):
        _, p, _ = compute_reward(state(), p)
    _, p, _ = compute_reward(state(cup_speed=1.0), p)
    assert p.stable_steps == 0
