"""Evaluation-only scope around the unchanged pinned V2 activation.

The activation checks a private capture directory; the strict training token
tap must see no GRPO_LAB_CAPTURE_DIR when OpenScience starts sampling.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat


if "GRPO_LAB_V2_RESIDENT_ENABLE" in os.environ:
    try:
        if os.environ["GRPO_LAB_V2_RESIDENT_ENABLE"] != "1":
            raise RuntimeError("resident opt-in must be 1")
        if "GRPO_LAB_CAPTURE_DIR" in os.environ:
            raise RuntimeError("strict training capture was inherited")
        root = Path(__file__).resolve().parents[2] / "experiments/QATSERVICEV7"
        expected_capture = root / "capture"
        capture = os.environ.get("GRPO_LAB_QATSERVICEV7_ACTIVATION_CAPTURE_DIR")
        imports = os.environ.get("GRPO_LAB_V2_IMPORT_DIR")
        if (capture != str(expected_capture) or imports != str(root / "imports")
                or not os.environ.get("INVOCATION_ID")):
            raise RuntimeError("evaluation activation binding differs")
        for path in (expected_capture, Path(imports)):
            info = path.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o700):
                raise RuntimeError("activation directory is not private")
        os.environ["GRPO_LAB_CAPTURE_DIR"] = capture
        try:
            from vllm30_v2_activation_v5 import activate
            activate()
        finally:
            os.environ.pop("GRPO_LAB_CAPTURE_DIR", None)
        if "GRPO_LAB_CAPTURE_DIR" in os.environ:
            raise RuntimeError("strict training capture remains enabled")
        row = {"schema_version": 1, "event": "evaluation_capture_suppressed_after_activation",
               "pid": os.getpid(), "invocation_id": os.environ["INVOCATION_ID"],
               "activation_capture_dir": capture, "strict_capture_env_absent": True}
        raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        output = Path(imports) / f"eval-scope-{os.getpid()}.json"
        fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException as error:
        os.write(2, f"QATSERVICEV7 evaluation activation failed: {type(error).__name__}: {error}\n".encode())
        os._exit(86)
