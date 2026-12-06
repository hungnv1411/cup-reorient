def test_version():
    import mujoco
    assert mujoco.mj_versionString() == "4.1.0"


def test_viewer_importable():
    import mujoco.viewer  # noqa: F401
