# Robot dựng cốc bằng RL trong MuJoCo — Kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Môi trường MuJoCo tự viết + chính sách SAC học từ đầu để gắp và dựng cốc (nằm ngang / úp ngược / đứng sẵn), sau đó thay tư thế cốc lấy từ mô phỏng bằng dự đoán của một CNN tự huấn luyện từ ảnh camera.

**Architecture:** Gói Python `cupflip` gồm cảnh XML, môi trường Gymnasium trả về quan sát dạng Dict (`obs` cho actor, `priv` thêm cho critic), hàm thưởng thuần tách riêng, và module thị giác. Script ở `scripts/` chạy từng bậc huấn luyện / đánh giá. Gói `mujoco==4.1.0` dựng sẵn từ PyPI, cùng phiên bản với bản C ở `/home/hung/Apps/mujoco` (dùng simulate để xem cảnh).

**Tech Stack:** Python 3.12 (uv, `.venv`), MuJoCo 4.1.0 (PyPI, dựng sẵn), gymnasium, stable-baselines3 (SAC), torch CPU, tensorboard, imageio, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-cup-reorient-design.md`

## Global Constraints

- MuJoCo: `mujoco==4.1.0` (wheel dựng sẵn) trong `.venv`; không biên dịch. Bản C `/home/hung/Apps/mujoco/` chỉ dùng `bin/simulate` để xem cảnh.
- Không cài Python vào hệ thống. `uv` ở thư mục người dùng, Python 3.12 do uv quản lý, `.venv` trong thư mục dự án.
- Không mô hình huấn luyện sẵn (kể cả backbone ImageNet). Không động tác lập trình sẵn trong môi trường; không trình diễn mồi replay buffer.
- Trợ giúp được phép: reset "cốc trong kẹp" (tỉ lệ giảm dần về 0), HER (tuỳ chọn), critic xem `priv`.
- Thành công bắt buộc có gắp hai ngón + nhấc cốc (đáy > 2 cm khỏi bàn); trục cốc lệch z < 15°; kẹp đã nhả; ổn định N=10 bước. Cốc đứng sẵn: chỉ cần không bị đổ.
- Quan sát actor không có vận tốc cốc. Cờ chạm ngón được phép.
- Chỉ CPU. Mỗi bậc RL trên trạng thái mục tiêu ≤ ~3 giờ; nếu chưa đạt ≥ 80% thì thu hẹp bài toán trước (hướng cốc nằm cố định, vùng vị trí nhỏ hơn), rồi nới dần.
- Code ngắn, có chú thích giải thích lựa chọn RL. README tiếng Việt.

## Review Focus

1. **Ngón kẹp siết làm cốc văng / xuyên qua ngón** — người dùng thấy cốc bắn đi. Test `test_squeeze_holds_cup` (Task 2).
2. **Mô phỏng mất ổn định (NaN, cảnh báo MuJoCo)** — tập phải kết thúc sạch với phạt, không làm sập huấn luyện. Test `test_nan_state_terminates` (Task 4).
3. **Cốc bị đẩy khỏi vùng làm việc hoặc rơi khỏi bàn** — kết thúc tập với phạt −10. Test `test_out_of_workspace_terminates` (Task 4).
4. **"Nhấc" giả: cốc bị hất lên không trung mà không có kẹp giữ** — không được bật cờ `lifted_once`. Test `test_toss_does_not_count_as_lift` (Task 3).
5. **Kẹp che cốc / cốc ở rìa ảnh** — mạng thị giác vẫn phải trả về vector đơn vị hợp lệ; báo cáo sai số riêng cho ảnh bị che. Test `test_predict_returns_unit_axis` (Task 8) và chỉ số `occluded` trong Task 8.

---

## Cấu trúc file

```
pyproject.toml                 # phụ thuộc (trừ mujoco, cài riêng)
scripts/setup_env.sh           # uv + .venv + build mujoco vào bản cục bộ
scripts/view_scene.sh          # mở scene.xml bằng /home/hung/Apps/mujoco/bin/simulate
cupflip/assets/scene.xml       # bàn, cốc, kẹp, camera
cupflip/poses.py               # lấy mẫu tư thế ban đầu, trục cốc
cupflip/reward.py              # hàm thưởng thuần + trạng thái thành công
cupflip/env.py                 # CupFlipEnv (Gymnasium)
cupflip/policy.py              # extractor tách actor/critic (asymmetric)
cupflip/vision/model.py        # CupPoseCNN
cupflip/vision/data.py         # sinh ảnh + nhãn
cupflip/vision/wrapper.py      # VisionObsWrapper
scripts/train_policy.py        # SAC theo bậc
scripts/eval_policy.py         # tỉ lệ thành công theo tư thế, viewer, video
scripts/gen_images.py, scripts/train_vision.py
tests/...
README.md
```

---

### Task 1: Môi trường Python

**Files:**
- Create: `scripts/setup_env.sh`, `pyproject.toml`, `.gitignore` (`.venv/`, `runs/`, `data/`, `*.zip`, `*.pt`, `videos/`)
- Test: `tests/test_mujoco_version.py`

**Interfaces:**
- Produces: `.venv` (Python 3.12) có `mujoco==4.1.0`, gymnasium, stable-baselines3, torch (CPU index `https://download.pytorch.org/whl/cpu`), tensorboard, imageio[ffmpeg], pytest; gói `cupflip` cài dạng editable. Mọi lệnh sau chạy qua `.venv/bin/python`.

- [ ] **Step 1:** `git init` ở thư mục dự án.
- [ ] **Step 2:** Viết `scripts/setup_env.sh` (`set -euo pipefail`, idempotent): cài uv vào `~/.local/bin` nếu chưa có (installer chính thức), `uv python install 3.12`, `uv venv --python 3.12 .venv`, `uv pip install -e .` (pyproject ghim `mujoco==4.1.0`; torch lấy từ CPU index).
- [ ] **Step 3: Test**

```python
def test_version():
    import mujoco
    assert mujoco.mj_versionString() == "4.1.0"

def test_viewer_importable():
    import mujoco.viewer  # noqa: F401
```

- [ ] **Step 4:** `bash scripts/setup_env.sh && .venv/bin/pytest tests/test_mujoco_version.py -v` → PASS. Kiểm tra `python3 --version` hệ thống vẫn là 3.15 (không bị đổi).
- [ ] **Step 5:** Commit `chore: Python env with MuJoCo 4.1.0`.

### Task 2: Cảnh MuJoCo

**Files:**
- Create: `cupflip/__init__.py`, `cupflip/assets/scene.xml`, `scripts/view_scene.sh`
- Test: `tests/test_scene.py`

**Interfaces:**
- Produces (tên trong XML, các task sau dùng đúng tên này):
  - body `cup` (freejoint `cup_free`), geom đáy `cup_bottom`, các geom thành `cup_wall_*`; site `cup_center` ở tâm hình học; khung cục bộ của cốc: trục +z = đáy → miệng.
  - joint `gx`,`gy`,`gz` (slide), `gyaw` (hinge quanh z thế giới), `gpitch` (hinge quanh trục y cục bộ sau yaw); hai ngón `finger_l`,`finger_r` (slide, nối bằng `equality joint` để đối xứng); geom ngón `finger_l_pad`,`finger_r_pad`; site `grip_center` giữa hai ngón.
  - actuator position: `a_x`,`a_y`,`a_z`,`a_yaw`,`a_pitch`,`a_finger` (ctrl cho `finger_l`, 0 = đóng, 0.05 = mở hết mỗi bên → độ mở tối đa 0.10 m).
  - camera `cam_main` cố định nhìn chéo xuống (vd. pos (0.45, 0, 0.45), hướng về gốc).
  - Giới hạn: x,y ∈ [-0.3, 0.3]; z ∈ [0.0, 0.5] (của `grip_center` so với bàn, chọn offset cho phù hợp); yaw, pitch ∈ [-π, π].
- Thông số cốc (spec): cao 0.10, bán kính ngoài 0.04, thành dày 0.004, 16 hộp thành, khối lượng tổng 0.2 kg; lòng cốc tối màu (rgba ~0.1), thành ngoài sáng. timestep 0.002. Bàn: plane tại z=0.
- Không dùng gravity compensation giả cho cốc; kẹp có `gravcomp="1"` để actuator chỉ lo bám vị trí.

- [ ] **Step 1: Test**

```python
# helper trong test: load model, đặt cốc ở tư thế q, mj_step 1000 lần
def test_scene_loads(): ...                       # MjModel.from_xml_path không lỗi
def test_cup_rests_upright_lying_inverted():      # mỗi tư thế: sau 2 s, vận tốc cốc < 1e-2, tâm cốc z ≈ 0.05 (đứng/úp) hoặc ≈ 0.04 (nằm) ±0.005
def test_actuators_track_targets():               # đặt ctrl a_x=0.1,a_z=0.2,a_yaw=1.0,a_pitch=1.5 → sau 2 s qpos lệch < 0.01
def test_squeeze_holds_cup():                     # đặt kẹp quanh cốc nằm, đóng ngón, nhấc z lên 0.15 trong 2 s: cốc lên theo (tâm z > 0.12), tốc độ cốc trong lúc giữ < 0.5 m/s, không NaN
```

- [ ] **Step 2:** Chạy → FAIL (chưa có XML).
- [ ] **Step 3:** Viết `scene.xml`. Ma sát ngón cao (vd. 1.5), `condim="4"` cho ngón–cốc để giữ chắc; chỉnh `kp` actuator cho test 3–4 qua.
- [ ] **Step 4:** Chạy `pytest tests/test_scene.py -v` → PASS. Chạy `bash scripts/view_scene.sh` (gọi `/home/hung/Apps/mujoco/bin/simulate cupflip/assets/scene.xml`) để người dùng nhìn cảnh.
- [ ] **Step 5:** Commit `feat: MuJoCo scene with cup and floating gripper`.

### Task 3: Tư thế ban đầu và hàm thưởng

**Files:**
- Create: `cupflip/poses.py`, `cupflip/reward.py`
- Test: `tests/test_poses.py`, `tests/test_reward.py`

**Interfaces:**
- Produces:
  - `Pose = Literal["upright", "lying", "inverted"]`
  - `sample_cup_qpos(pose: Pose, rng: np.random.Generator, xy_range: float = 0.10, fixed_lying_yaw: float | None = None) -> np.ndarray` (7: pos + quat wxyz, tâm cốc đặt đúng độ cao nghỉ)
  - `cup_axis(quat_wxyz: np.ndarray) -> np.ndarray` (3, đơn vị; trục +z cục bộ của cốc trong thế giới)
  - `@dataclass StepState`: `grip_pos, cup_pos, cup_axis, cup_speed, contact_l, contact_r, cup_bottom_z, start_pose`
  - `@dataclass Progress`: `lifted_once: bool = False; stable_steps: int = 0`
  - `compute_reward(s: StepState, p: Progress) -> tuple[float, Progress, bool]` (thưởng, tiến trình mới, success)
- Giá trị khởi đầu (spec 6.5; tinh chỉnh được, ghi lại khi đổi): `-0.01`/bước; reach `0.5*(1 - tanh(5*d))`, d = ‖grip−cup‖; grasp `+0.5` khi cả hai cờ chạm; lift `+1.0*min(h,0.05)/0.05` khi đang kẹp; upright `2.0*(axis·ẑ+1)/2` **chỉ khi đang kẹp hoặc `lifted_once`**; success `+50`.
- `lifted_once` bật khi `contact_l and contact_r and cup_bottom_z > 0.02`. `cup_bottom_z` = z thấp nhất của cốc (tính từ tư thế, không phải tâm).
- Đứng thẳng: `axis·ẑ > cos(15°)`. Ổn định: đứng thẳng, tâm cốc z ∈ [0.045, 0.055], không chạm ngón, `cup_speed < 0.05`; đếm `stable_steps`, success khi ≥ 10 và (`lifted_once` hoặc `start_pose == "upright"`).

- [ ] **Step 1: Test**

```python
def test_axis_per_pose():          # upright → ≈(0,0,1); inverted → ≈(0,0,-1); lying → |axis_z| < 1e-6
def test_xy_within_range():        # 1000 mẫu, |x|,|y| ≤ 0.10
def test_fixed_lying_yaw():        # fixed_lying_yaw=0 → axis ≈ (±1,0,0)
def test_toss_does_not_count_as_lift():   # cup_bottom_z=0.1, contact_l=False → lifted_once vẫn False
def test_upright_bonus_gated():    # đứng thẳng nhưng chưa kẹp/nhấc, start_pose="lying" → thưởng không chứa phần upright, success False
def test_success_after_lift_and_stable():  # lifted_once=True, 10 bước ổn định → success True ở bước thứ 10, không sớm hơn
def test_upright_start_needs_no_lift():    # start_pose="upright", 10 bước ổn định → success
```

- [ ] **Step 2:** Chạy → FAIL. **Step 3:** Cài đặt. **Step 4:** `pytest tests/test_poses.py tests/test_reward.py -v` → PASS.
- [ ] **Step 5:** Commit `feat: pose sampling and reward`.

### Task 4: Môi trường Gymnasium

**Files:**
- Create: `cupflip/env.py`
- Test: `tests/test_env.py`

**Interfaces:**
- Consumes: Task 2 tên XML; Task 3 `sample_cup_qpos`, `cup_axis`, `StepState`, `Progress`, `compute_reward`.
- Produces: `CupFlipEnv(gym.Env)`
  - `__init__(self, poses: Sequence[Pose] = ("lying",), xy_range=0.10, fixed_lying_yaw: float | None = None, p_in_hand: float = 0.0, obs_noise: tuple[float, float] = (0.0, 0.0), max_steps=200, render_mode: str | None = None)`; `obs_noise` = (độ lệch góc trục, rad; độ lệch vị trí, m).
  - `set_p_in_hand(self, p: float) -> None` (callback curriculum gọi).
  - `observation_space = Dict(obs=Box(19,), priv=Box(12,))`.
    - `obs` (theo thứ tự, hằng `OBS_SLICES` để Task 9 thay đúng chỗ): grip_pos 3 | sin,cos yaw 2 | sin,cos pitch 2 | finger_width 1 | **cup_pos 3 | cup_axis 3 | cup_pos−grip_pos 3** | contact_l, contact_r 2.
    - `priv`: cup quat 4 | cup linvel 3 | cup angvel 3 | lifted_once 1 | grasped 1.
  - `action_space = Box(-1, 1, (6,))`: delta x,y,z (×0.02 m), delta yaw, pitch (×0.1 rad), ngón: tuyệt đối, [-1,1] → độ mở [0, 0.05] mỗi bên.
  - Điều khiển 20 Hz: 25 bước vật lý mỗi `step`.
  - `info`: `{"success": bool, "start_pose": Pose, "is_success": bool}` (`is_success` cho SB3).
  - `reset`: với xác suất `p_in_hand` (và pose ≠ upright) dùng `_reset_in_hand()`: kẹp nhìn từ trên xuống, yaw sao cho hướng đóng ngón ⟂ hình chiếu trục cốc, ngón đóng, 50 bước ổn định, nâng 0.05 m với xác suất 0.5. Bước này chỉ đặt **trạng thái đầu**, không điều khiển trong tập.
  - Kết thúc: success; tâm cốc |x| hoặc |y| > 0.3 hoặc z < −0.05 (phạt −10, terminated); `not np.isfinite(qpos).all()` hoặc cảnh báo bất ổn của MuJoCo (phạt −10, terminated, reset sạch). Truncate ở `max_steps`.
  - `render()`: `render_mode="rgb_array"` trả ảnh từ `cam_main` 480×480; `"human"` dùng `mujoco.viewer.launch_passive`.
  - `render_camera(self, size: int = 96) -> np.ndarray` (uint8 H×W×3 từ `cam_main`) — Task 7–9 dùng.
- Nhiễu `obs_noise`: xoay `cup_axis` một góc ~N(0, σ_axis) quanh trục ngẫu nhiên ⟂; cộng N(0, σ_pos) vào `cup_pos`; áp trước khi tính phần tương đối. Không nhiễu vào `priv`.

- [ ] **Step 1: Test**

```python
def test_check_env():                     # gymnasium.utils.env_checker.check_env(CupFlipEnv()) không lỗi
def test_obs_shapes_and_slices():         # obs (19,), priv (12,), OBS_SLICES["cup_axis"] khớp cup_axis thật khi obs_noise=0
def test_random_actions_200_steps():      # mọi pose, không exception, obs hữu hạn
def test_in_hand_reset_is_grasped():      # p_in_hand=1, pose="lying": sau reset contact_l và contact_r đều 1
def test_out_of_workspace_terminates():   # đặt qpos cốc x=0.35 → terminated, reward ≤ −10
def test_nan_state_terminates():          # gán qvel cốc = 1e10 → step trả terminated, không exception; reset sau đó hoạt động
def test_obs_noise_changes_only_cup_fields()
```

- [ ] **Step 2:** FAIL. **Step 3:** Cài đặt. **Step 4:** `pytest tests/test_env.py -v` → PASS; ghi số bước/giây của env (đo trong test hoặc script nhỏ) vào commit message — kỳ vọng ≥ 1000 step/s đơn luồng.
- [ ] **Step 5:** Commit `feat: CupFlipEnv`.

### Task 5: SAC bất đối xứng + script huấn luyện + đánh giá

**Files:**
- Create: `cupflip/policy.py`, `scripts/train_policy.py`, `scripts/eval_policy.py`
- Test: `tests/test_training_smoke.py`

**Interfaces:**
- Consumes: `CupFlipEnv`.
- Produces:
  - `ActorExtractor(BaseFeaturesExtractor)`: chỉ dùng key `obs`. `CriticExtractor`: nối `obs`+`priv`. Dùng qua `SAC("MultiInputPolicy", env, policy_kwargs=dict(share_features_extractor=False, ...))`; cách gắn extractor riêng cho actor/critic do implementer chọn (vd. subclass `SACPolicy` ghi đè `make_actor`/`make_critic`), miễn test dưới qua.
  - `scripts/train_policy.py --stage {1,2} --steps N --n-envs 4 --out runs/stage1 [--init runs/stage1/final.zip] [--fixed-lying-yaw 0] [--xy-range 0.05]`
    - stage 1: `poses=("lying",)`, stage 2: `("lying","inverted","upright")`, `obs_noise=(radians(5), 0.005)`.
    - Curriculum callback: `p_in_hand` giảm tuyến tính 0.5 → 0 trong 50% số bước đầu.
    - Lưu checkpoint mỗi 50k bước, `final.zip`, log TensorBoard `runs/<stage>/tb` có `rollout/success_rate`.
    - SAC mặc định: lr 3e-4, buffer 1e6, batch 256, learning_starts 5000, gamma 0.98.
  - `scripts/eval_policy.py MODEL --episodes 100 [--poses ...] [--viewer] [--video out.mp4] [--vision CNN.pt]` → in bảng tỉ lệ thành công theo từng pose và tổng; trả JSON vào stdout dòng cuối.

- [ ] **Step 1: Test**

```python
def test_actor_ignores_priv():   # hai quan sát cùng obs, khác priv → actor cho cùng hành động (deterministic)
def test_critic_uses_priv():     # khác priv → giá trị Q khác
def test_train_smoke(tmp_path):  # train 3000 bước, 2 env → có final.zip
def test_eval_smoke(tmp_path):   # eval 3 tập trên model smoke → JSON có keys "lying","overall"
```

- [ ] **Step 2–4:** FAIL → cài đặt → `pytest tests/test_training_smoke.py -v` PASS.
- [ ] **Step 5:** Commit `feat: asymmetric SAC training and evaluation scripts`.

### Task 6: Huấn luyện bậc 1 và bậc 2 (chạy thật)

**Files:**
- Create: `docs/results.md` (ghi lại cấu hình, thời gian, tỉ lệ thành công, thay đổi hàm thưởng nếu có)

- [ ] **Step 1:** Bậc 1: `python scripts/train_policy.py --stage 1 --steps 1000000 --out runs/stage1` chạy nền; theo dõi TensorBoard.
- [ ] **Step 2:** `python scripts/eval_policy.py runs/stage1/final.zip --episodes 100` → mục tiêu `lying ≥ 0.80`. Nếu sau ~3 giờ chưa đạt: thu hẹp (`--fixed-lying-yaw 0`, rồi `--xy-range 0.05`) và/hoặc chỉnh trọng số thưởng; ghi mọi thay đổi vào `docs/results.md`; khi đạt, nới dần lại. Không đổi điều kiện thành công.
- [ ] **Step 3:** Ghi video `--video videos/stage1.mp4` (ít nhất một tập thành công) và kiểm tra bằng mắt rằng robot gắp + nhấc (không đẩy/lăn).
- [ ] **Step 4:** Bậc 2: `--stage 2 --init runs/stage1/final.zip --steps 1500000 --out runs/stage2`; mục tiêu mỗi pose ≥ 0.80; quy tắc thu hẹp như trên. Video `videos/stage2_{lying,inverted,upright}.mp4`.
- [ ] **Step 5:** Commit `docs: stage 1-2 training results` (không commit model/video, chỉ `docs/results.md`).

### Task 7: Sinh dữ liệu ảnh

**Files:**
- Create: `cupflip/vision/__init__.py`, `cupflip/vision/data.py`, `scripts/gen_images.py`
- Test: `tests/test_vision_data.py`

**Interfaces:**
- Consumes: `CupFlipEnv.render_camera`, chính sách bậc 2.
- Produces: `generate(n_static: int, n_rollout: int, policy_path: str | None, out: str, size=96, seed=0) -> None` ghi `out` (.npz): `images uint8 (N,96,96,3)`, `axis float32 (N,3)`, `pos float32 (N,3)`, `occluded bool (N,)`, `source` (0 static, 1 rollout).
  - static: cốc tư thế/vị trí ngẫu nhiên (cả ba pose), kẹp ở vị trí ngẫu nhiên trên cao; ngẫu nhiên hoá nhẹ màu bàn và hướng đèn.
  - rollout: chạy chính sách với nhiễu hành động N(0, 0.3), lưu mỗi bước thứ 3.
  - `occluded`: tỉ lệ pixel cốc nhìn thấy < 50% so với khi ẩn kẹp (dùng segmentation render của MuJoCo).
  - Offscreen: `MUJOCO_GL=egl` (thử `osmesa` nếu egl lỗi; ghi lại cái dùng được trong README).
- Mặc định script: 15000 static + 15000 rollout → `data/cup_images.npz`.

- [ ] **Step 1: Test** `test_generate_small(tmp_path)`: n_static=20, n_rollout=20 với `policy_path=None` (hành động ngẫu nhiên) → shapes đúng, ‖axis‖=1 ±1e-5, ảnh không phải toàn một màu.
- [ ] **Step 2–4:** FAIL → cài đặt → PASS; chạy script đầy đủ.
- [ ] **Step 5:** Commit `feat: synthetic image dataset generator`.

### Task 8: CNN đoán tư thế cốc

**Files:**
- Create: `cupflip/vision/model.py`, `scripts/train_vision.py`
- Test: `tests/test_vision_model.py`

**Interfaces:**
- Produces:
  - `CupPoseCNN(nn.Module)`: 4 conv (32, 64, 64, 128; kernel 3–5; stride 2; ReLU) → MLP 256 → 6; khởi tạo ngẫu nhiên. `forward(x: Tensor[B,3,96,96] float in [0,1]) -> tuple[axis: Tensor[B,3] (đã chuẩn hoá), pos: Tensor[B,3]]`.
  - `load_predictor(path: str) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]` nhận ảnh uint8 96×96×3, trả (axis, pos) numpy.
  - Loss: `(1 - cos(axis_pred, axis)).mean() + 10 * mse(pos_pred, pos)`.
  - `scripts/train_vision.py --data data/cup_images.npz --epochs 20 --out runs/vision/cnn.pt`: chia 90/10, Adam 1e-3, augment nhẹ (độ sáng); in median góc lệch (độ) và sai số vị trí (cm) trên tập test, tách theo `occluded`.
- Mục tiêu: median góc < 10°, sai số vị trí median < 1 cm trên ảnh không bị che. Ảnh bị che: chỉ báo cáo.

- [ ] **Step 1: Test**

```python
def test_predict_returns_unit_axis():  # ảnh ngẫu nhiên → ‖axis‖ = 1 ±1e-5, pos hữu hạn
def test_overfits_tiny_batch():        # 32 ảnh, 200 bước → loss giảm ≥ 90%
```

- [ ] **Step 2–4:** FAIL → cài đặt → PASS; huấn luyện thật, dán số liệu vào `docs/results.md`.
- [ ] **Step 5:** Commit `feat: cup pose CNN`.

### Task 9: Ghép thị giác + chính sách

**Files:**
- Create: `cupflip/vision/wrapper.py`
- Modify: `scripts/eval_policy.py` (cờ `--vision`)
- Test: `tests/test_vision_wrapper.py`

**Interfaces:**
- Consumes: `OBS_SLICES`, `render_camera`, `load_predictor`.
- Produces: `VisionObsWrapper(gym.ObservationWrapper)`: `__init__(self, env: CupFlipEnv, predictor)`; ở **mọi bước** render `cam_main` 96×96, thay `cup_pos`, `cup_axis`, `cup_pos−grip_pos` trong `obs` bằng dự đoán. `priv` giữ nguyên (chỉ critic dùng, không ảnh hưởng hành động khi đánh giá). Phần thưởng và điều kiện thành công vẫn tính từ trạng thái thật.
- Tuỳ chọn: `train_policy.py --stage 2 --vision runs/vision/cnn.pt --init runs/stage2/final.zip` để tinh chỉnh nếu tỉ lệ thành công tụt > 20 điểm.

- [ ] **Step 1: Test**

```python
def test_wrapper_replaces_only_cup_fields():  # predictor giả trả axis=(1,0,0), pos=(0,0,0.5) → obs đúng các slice đó, phần còn lại bằng obs gốc
def test_wrapper_calls_predictor_every_step() # đếm số lần gọi = số step + 1 (reset)
```

- [ ] **Step 2–4:** FAIL → cài đặt → PASS.
- [ ] **Step 5:** Đánh giá: `eval_policy.py runs/stage2/final.zip --episodes 100` và `... --vision runs/vision/cnn.pt`; ghi bảng so sánh theo pose vào `docs/results.md`; video `videos/vision_*.mp4`.
- [ ] **Step 6:** Commit `feat: vision-in-the-loop evaluation`.

### Task 10: README

**Files:** Create `README.md` (tiếng Việt)

- [ ] **Step 1:** Viết: cài đặt (`scripts/setup_env.sh`), xem cảnh bằng simulate, lệnh từng bậc, cách đọc TensorBoard, xem kết quả cuối (`eval_policy.py --viewer --vision ...`), và một mục "Vì sao thiết kế như vậy" (quan sát, hành động, hàm thưởng + chặn mẹo đẩy cốc, reset trong kẹp, critic bất đối xứng, nhiễu quan sát).
- [ ] **Step 2:** Làm theo README từ một shell mới: `pytest -q` PASS và `eval_policy.py ... --episodes 5` chạy.
- [ ] **Step 3:** Commit `docs: README`.
