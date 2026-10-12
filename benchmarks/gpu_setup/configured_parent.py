"""Add the validated NCCL SYS cutoff to the unchanged CURRENT manifest."""
from pathlib import Path

import current_parent


qualified_build = current_parent.parent.build


def configured_build(args):
    manifest, ready = qualified_build(args)
    if manifest is not None:
        command = manifest["command"]
        boundary = command.index("/usr/bin/python3")
        command[boundary:boundary] = ["NCCL_P2P_LEVEL=SYS"]
        source = Path(__file__).resolve()
        manifest["source_sha256"][str(source.relative_to(current_parent.ROOT))] = current_parent.parent.p.sha(source)
        manifest["gpu_setup_nccl_p2p_level"] = "SYS"
    return manifest, ready


if __name__ == "__main__":
    current_parent.parent.build = configured_build
    current_parent.main()
