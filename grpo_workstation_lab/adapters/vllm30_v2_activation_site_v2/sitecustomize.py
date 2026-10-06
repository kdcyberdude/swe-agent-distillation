"""Fail-closed activation for only explicitly opted-in lab Python processes."""
import os
import sys

if "GRPO_LAB_V2_RESIDENT_ENABLE" in os.environ:
    if os.environ["GRPO_LAB_V2_RESIDENT_ENABLE"] != "1":
        os.write(2, b"V2 resident opt-in must be 1\n")
        os._exit(86)
    try:
        from vllm30_v2_activation_v2 import activate
        activate()
    except BaseException as error:
        os.write(2, f"V2 resident activation failed: {type(error).__name__}: {error}\n".encode())
        os._exit(86)
