import numpy as np

from cupflip.reward import Progress, StepState, compute_reward

UP = np.array([0, 0, 1.0])


def state(**kw):
    d = dict(grip_pos=np.array([0, 0, 0.3]), cup_pos=np.array([0, 0, 0.05]), cup_axis=UP, cup_speed=0.0,
             contact_l=False, contact_r=False, cup_bottom_z=0.0, start_pose="lying", is_last=False, opposed=True)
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
    assert r_g_up - r_g_down == 1.0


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


def test_upright_start_judged_at_end_only():
    # đứng sẵn: không thành công sớm sau 10 bước; chỉ xét ở bước cuối (không bị đổ)
    p = Progress()
    for _ in range(30):
        _, p, ok = compute_reward(state(start_pose="upright"), p)
        assert not ok
    _, p, ok = compute_reward(state(start_pose="upright", is_last=True), p)
    assert ok


def test_upright_start_toppled_fails():
    p = Progress()
    _, p, _ = compute_reward(state(start_pose="upright", cup_axis=np.array([1.0, 0, 0])), p)
    _, p, ok = compute_reward(state(start_pose="upright", is_last=True), p)
    assert not ok


def test_opposed_contacts_required_for_grasp():
    # hai ngón chạm nhưng không đối diện (ấn từ trên / móc trong miệng cốc): không phải gắp
    r_press, p, _ = compute_reward(state(contact_l=True, contact_r=True, opposed=False, cup_bottom_z=0.3), Progress())
    r_none, _, _ = compute_reward(state(cup_bottom_z=0.3), Progress())
    assert not p.lifted_once and r_press == r_none


def disc(rewards, g=0.98):
    return sum(r * g**t for t, r in enumerate(rewards))


def test_success_beats_holding_forever():
    """Chặn tối ưu cục bộ 'giữ cốc trên không mãi mãi': tổng thưởng chiết khấu của đường thành công phải lớn hơn."""
    hold = dict(contact_l=True, contact_r=True, cup_bottom_z=0.05, cup_pos=np.array([0, 0, 0.1]), grip_pos=np.array([0, 0, 0.1]))
    p, rs = Progress(), []
    for _ in range(600):
        r, p, _ = compute_reward(state(**hold), p)
        rs.append(r)
    hold_ret = disc(rs)
    p, rs = Progress(), []
    for _ in range(15):  # đang giữ thẳng, hạ xuống
        r, p, _ = compute_reward(state(**hold), p)
        rs.append(r)
    for _ in range(10):  # nhả, đứng yên trên bàn, grip vẫn gần cốc
        r, p, ok = compute_reward(state(grip_pos=np.array([0, 0, 0.1])), p)
        rs.append(r)
    assert ok and disc(rs) > hold_ret


def test_holding_tilted_worse_than_upright():
    g = dict(contact_l=True, contact_r=True, cup_bottom_z=0.05)
    up, _, _ = compute_reward(state(**g), Progress())
    tilt, _, _ = compute_reward(state(cup_axis=np.array([1.0, 0, 0]), **g), Progress())
    assert up > tilt


def test_unstable_resets_counter():
    p = Progress(lifted_once=True)
    for _ in range(5):
        _, p, _ = compute_reward(state(), p)
    _, p, _ = compute_reward(state(cup_speed=1.0), p)
    assert p.stable_steps == 0
