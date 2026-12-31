"""Installed environment discovery callback."""


def register() -> None:
    # Import only for configuration/runtime registration side effects.
    import wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg  # noqa: F401
    import wuji_mxlab.tasks.pen_spin.supermimic  # noqa: F401
    import wuji_mxlab.tasks.reorient.reorient_env_cfg  # noqa: F401
    import wuji_mxlab.tasks.reorient.supermimic  # noqa: F401
