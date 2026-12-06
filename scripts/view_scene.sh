#!/usr/bin/env bash
# Mở cảnh bằng bản simulate của MuJoCo C cục bộ để kiểm tra cảnh độc lập với Python.
exec /home/hung/Apps/mujoco/bin/simulate "$(dirname "$0")/../cupflip/assets/scene.xml"
