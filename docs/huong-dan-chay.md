# Hướng dẫn chạy từng bước

Mọi lệnh chạy từ thư mục dự án `/home/hung/Projects/gripper`, trong **shell đăng nhập bình thường** (EGL cần biến môi trường của người dùng; môi trường bị xoá sạch như `env -i` sẽ làm crash khi render ảnh).

Thời gian dưới đây là ước lượng từ máy này (10 lõi CPU): khoảng 180 bước môi trường/giây khi huấn luyện SAC với `--n-envs 4 --gradient-steps 2`.

## 0. Chuẩn bị

```bash
bash scripts/setup_env.sh        # lần đầu; chạy lại an toàn
.venv/bin/pytest -q              # kỳ vọng: 41 passed (~1 phút)
bash scripts/view_scene.sh       # (tuỳ chọn) xem cảnh bằng simulate
```

Nếu `simulate` mở được cảnh, bạn thấy bàn, cốc và kẹp hai ngón màu xanh ở trên cao.

## 1. Bậc 1: cốc nằm ngang (~1,5 giờ cho 1 triệu bước)

Xoá kết quả cũ trước (chạy thử trước đó dùng hàm thưởng cũ):

```bash
rm -rf runs/stage1
.venv/bin/python scripts/train_policy.py --stage 1 --steps 1000000 --n-envs 4 --gradient-steps 2 --out runs/stage1 \
  > runs/stage1.log 2>&1 &
```

(Tạo thư mục `runs` nếu chưa có: `mkdir -p runs`.)

**Theo dõi:**

```bash
.venv/bin/tensorboard --logdir runs      # mở http://localhost:6006
tail -n 20 runs/stage1.log
```

Trong TensorBoard xem:
- `rollout/success_rate`: tỉ lệ thành công khi huấn luyện. Lúc đầu có trợ giúp "cốc trong kẹp" (giảm từ 0,5 về 0 trong nửa đầu số bước), nên sau nửa đầu mới phản ánh đúng.
- `rollout/ep_rew_mean`: thưởng trung bình mỗi tập.
- `train/critic_loss`, `train/ent_coef`: nếu critic_loss tăng vọt hoặc ent_coef rơi về ~0 sớm thì học không ổn.

Checkpoint lưu mỗi 50k bước ở `runs/stage1/ckpt_*.zip`; mô hình cuối là `runs/stage1/final.zip`. Có thể đánh giá checkpoint giữa chừng mà không cần dừng huấn luyện.

**Đánh giá (xong thì chạy):**

```bash
mkdir -p videos
.venv/bin/python scripts/eval_policy.py runs/stage1/final.zip --episodes 100 --poses lying --video videos/stage1.mp4
```

- `--episodes` là số tập **cho mỗi tư thế**. Dòng cuối là JSON.
- Mục tiêu: `lying ≥ 0.80`.
- Mở `videos/stage1.mp4` (3 tập đầu) và nhìn bằng mắt: robot phải **gắp bằng hai ngón, nhấc lên, dựng thẳng rồi nhả**. Nếu chỉ đẩy hoặc lăn cốc thì kết quả không đáng tin dù tỉ lệ cao.

### Nếu sau ~3 giờ chưa đạt 80%

Làm theo thứ tự, ghi lại mỗi thay đổi vào `docs/results.md`:

1. Thu hẹp bài toán: thêm `--fixed-lying-yaw 0` (hướng cốc nằm cố định), huấn luyện lại.
2. Thu hẹp thêm: `--xy-range 0.05` (vùng đặt cốc nhỏ hơn).
3. Khi đạt thì nới dần lại (bỏ `--fixed-lying-yaw`, rồi tăng `--xy-range`), có thể dùng `--init runs/stage1/final.zip` để tiếp tục.
4. Chỉnh trọng số thưởng trong `cupflip/reward.py` (phần `compute_reward`). **Không đổi điều kiện thành công.** Sau khi chỉnh, chạy lại `pytest tests/test_reward.py`: test `test_success_beats_holding_forever` bảo đảm đường thành công vẫn có tổng thưởng chiết khấu lớn hơn việc giữ cốc trên không mãi mãi.

Dấu hiệu cần chỉnh thưởng: `success_rate` luôn 0 trong khi `ep_rew_mean` cao và `ep_len_mean` gần 200. Nghĩa là robot gắp được và giữ cốc nhưng không bao giờ nhả.

## 2. Bậc 2: thêm cốc úp ngược và đứng sẵn (~2 giờ cho 1,5 triệu bước)

```bash
.venv/bin/python scripts/train_policy.py --stage 2 --init runs/stage1/final.zip --steps 1500000 \
  --n-envs 4 --gradient-steps 2 --out runs/stage2 > runs/stage2.log 2>&1 &
```

Nếu ở bậc 1 bạn phải thu hẹp, truyền lại các cờ `--fixed-lying-yaw` / `--xy-range` tương ứng.

Đánh giá từng tư thế và quay video:

```bash
.venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --episodes 100
for p in lying inverted upright; do
  .venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --episodes 3 --poses $p --video videos/stage2_$p.mp4
done
```

Mục tiêu: mỗi tư thế ≥ 0,80. **Đọc từng tư thế riêng, đừng nhìn `overall`**: cốc đứng sẵn gần như luôn "thành công" (chỉ cần không bị đổ), nên kéo `overall` lên.

## 3. Bậc 3: sinh ảnh và huấn luyện CNN

```bash
.venv/bin/python scripts/gen_images.py --policy runs/stage2/final.zip    # 15000 ảnh tĩnh + 15000 ảnh khi chạy chính sách
.venv/bin/python scripts/train_vision.py --epochs 20                     # -> runs/vision/cnn.pt
```

`gen_images.py` ghi `data/cup_images.npz` (có thể chạy thử nhỏ bằng `--n-static 200 --n-rollout 200 --out /tmp/test.npz`). `train_vision.py` in sai số trên tập test, tách theo ảnh bị che:

- Mục tiêu: median góc lệch < 10° và median sai số vị trí < 1 cm trên ảnh **không bị che**.
- Ảnh bị che chỉ báo cáo, không có ngưỡng.

Nếu chưa đạt, tăng `--epochs` hoặc sinh thêm ảnh.

## 4. Bậc 4: chính sách nhìn bằng camera

```bash
.venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --episodes 100                              # trạng thái thật
.venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --episodes 100 --vision runs/vision/cnn.pt  # qua camera
for p in lying inverted upright; do
  .venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --episodes 3 --poses $p \
    --vision runs/vision/cnn.pt --video videos/vision_$p.mp4
done
.venv/bin/python scripts/eval_policy.py runs/stage2/final.zip --episodes 3 --vision runs/vision/cnn.pt --viewer   # xem trực tiếp
```

So sánh hai bảng theo từng tư thế. Nếu tỉ lệ thành công tụt hơn 20 điểm, tinh chỉnh chính sách với đầu vào từ camera:

```bash
.venv/bin/python scripts/train_policy.py --stage 2 --vision runs/vision/cnn.pt --init runs/stage2/final.zip \
  --steps 500000 --n-envs 4 --gradient-steps 2 --out runs/stage2_vision
```

(Chạy này chậm hơn vì mỗi bước phải render ảnh và chạy CNN.)

## 5. Ghi kết quả

Tạo `docs/results.md` (README đang trỏ tới file này) gồm: cấu hình đã chạy (cờ, số bước, thời gian), tỉ lệ thành công từng tư thế ở mỗi bậc, mọi thay đổi trọng số thưởng hoặc thu hẹp bài toán, số liệu CNN (góc, vị trí, ảnh bị che) và bảng so sánh trạng thái thật với camera.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Crash khi render ảnh (EGL) | Chạy trong shell đăng nhập bình thường; nếu vẫn lỗi, thử `MUJOCO_GL=osmesa` |
| `success_rate` luôn 0, `ep_len_mean` ≈ 200 | Robot giữ cốc mà không nhả: xem mục "Nếu chưa đạt" ở bậc 1 |
| Huấn luyện chậm hơn ~180 bước/giây | Có tiến trình khác đang chiếm CPU (ví dụ chạy `pytest` song song) |
| Cần dừng huấn luyện | `pkill -f scripts/train_policy.py` |
| Muốn tiếp tục từ checkpoint | `--init runs/stage1/ckpt_NNNNNN_steps.zip`; bộ đệm replay không được lưu nên học lại từ đầu bộ đệm (5000 bước đầu không cập nhật) |
