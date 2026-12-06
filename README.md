# Robot dựng cốc bằng học tăng cường (MuJoCo + SAC + CNN)

Kẹp hai ngón "bay" trong MuJoCo học (từ đầu, không mô hình huấn luyện sẵn) cách **gắp, nhấc và dựng thẳng** một chiếc cốc
đang nằm ngang / úp ngược / đứng sẵn. Sau đó tư thế cốc lấy từ mô phỏng được thay bằng dự đoán của một CNN tự huấn luyện
từ ảnh camera.

## Cài đặt

```bash
bash scripts/setup_env.sh            # cài uv (nếu chưa có), Python 3.12, .venv và mọi gói (mujoco==4.1.0 dựng sẵn, torch CPU)
.venv/bin/pytest -q                  # kiểm tra
bash scripts/view_scene.sh           # xem cảnh bằng simulate của MuJoCo C ở /home/hung/Apps/mujoco
```

Python hệ thống không bị thay đổi; mọi thứ nằm trong `.venv`. Ảnh offscreen dùng `MUJOCO_GL=egl` (đã đặt sẵn trong `cupflip/__init__.py`; nếu EGL lỗi trên máy khác, thử `MUJOCO_GL=osmesa`).

## Chạy từng bậc

```bash
# Bậc 1: cốc nằm ngang
.venv/bin/python scripts/train_policy.py --stage 1 --steps 1000000 --out runs/stage1
.venv/bin/python scripts/eval_policy.py runs/stage1/final.zip --episodes 100 --poses lying --video videos/stage1.mp4

# Bậc 2: thêm cốc úp ngược và đứng sẵn (khởi tạo từ bậc 1)
.venv/bin/python scripts/train_policy.py --stage 2 --init runs/stage1/final.zip --steps 1500000 --out runs/stage2
.venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --episodes 100

# Bậc 3: sinh ảnh và huấn luyện CNN
.venv/bin/python scripts/gen_images.py --policy runs/stage2/final.zip     # -> data/cup_images.npz
.venv/bin/python scripts/train_vision.py --epochs 20                      # -> runs/vision/cnn.pt

# Bậc 4: chính sách nhìn bằng camera
.venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --vision runs/vision/cnn.pt --episodes 100
.venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --vision runs/vision/cnn.pt --episodes 3 --viewer
```

Nếu bậc 1/2 chưa đạt ≥ 80%: thu hẹp (`--fixed-lying-yaw 0`, `--xy-range 0.05`), đạt rồi nới dần. Kết quả thực tế ở `docs/results.md`.

**TensorBoard:** `.venv/bin/tensorboard --logdir runs` rồi xem `rollout/success_rate` (tỉ lệ thành công khi huấn luyện, có
trợ giúp "cốc trong kẹp" nên thấp hơn/cao hơn đánh giá thật), `rollout/ep_rew_mean`, `train/critic_loss`, `train/ent_coef`.

## Vì sao thiết kế như vậy

- **Quan sát** (`obs`, 19 số): vị trí/góc kẹp, độ mở ngón, vị trí cốc, **vector trục cốc** (đáy → miệng; mã hoá cả ba tư thế),
  vector kẹp→cốc, hai cờ chạm ngón. Không có vận tốc cốc vì camera không đo được; nhờ vậy sang bậc camera chỉ phải đổi
  nguồn của các trường về cốc (`OBS_SLICES`).
- **Hành động**: delta nhỏ cho x, y, z, yaw, pitch (chuyển động mượt, không giật) + độ mở ngón tuyệt đối. Kẹp "bay" qua các
  khớp có actuator vị trí; pitch quanh trục đóng ngón để lật cốc nằm thành đứng.
- **Hàm thưởng** (`cupflip/reward.py`): thưởng dày chia giai đoạn (tiến lại → gắp → nhấc → thẳng đứng → thành công). Thưởng độ
  thẳng **chỉ tính khi đang kẹp hoặc đã từng kẹp-nhấc**, và "đã nhấc" đòi hỏi cả hai ngón chạm: đẩy, lăn hay hất cốc cho đứng
  lên đều không được thưởng và không tính là thành công.
- **Reset "cốc trong kẹp"**: một phần tập (giảm dần 0.5 → 0) bắt đầu khi cốc đã nằm trong kẹp, giúp học ngược từ cuối. Chỉ đặt
  trạng thái đầu; mọi chuyển động trong tập đều do chính sách sinh ra.
- **Critic bất đối xứng**: critic thấy thêm `priv` (quaternion, vận tốc cốc, cờ tiến trình) để ước lượng giá trị tốt hơn;
  actor chỉ dùng `obs` nên triển khai được với camera.
- **Nhiễu quan sát** ở bậc 2 (5° trên trục, 5 mm trên vị trí) để chính sách chịu được sai số của CNN.
- **Kết thúc an toàn**: cốc ra khỏi vùng làm việc, hoặc mô phỏng mất ổn định (NaN / cảnh báo MuJoCo) → phạt −10 và kết thúc tập.
