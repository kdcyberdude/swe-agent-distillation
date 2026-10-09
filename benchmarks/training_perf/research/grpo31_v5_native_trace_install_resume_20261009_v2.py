"""Original v5 installer once, followed by a held timestamp-only overlay."""
def install():
    import grpo31_TRAIN7_action_journal_install_resume_20261009_v5 as original
    original.install()
    import grpo31_v5_native_trace_overlay_resume_20261009_v2 as overlay
    overlay.install()
