import os

# Render offscreen bằng EGL (không cần cửa sổ); phải đặt trước khi import mujoco.
os.environ.setdefault("MUJOCO_GL", "egl")
