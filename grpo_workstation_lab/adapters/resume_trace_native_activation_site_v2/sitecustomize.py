"""Training capture scope around the unchanged pinned V2 activation.

All actor and frozen compactor requests retain strict neutral raw capture.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat


if "GRPO_LAB_V2_RESIDENT_ENABLE" in os.environ:
    try:
        if os.environ["GRPO_LAB_V2_RESIDENT_ENABLE"] != "1":
            raise RuntimeError("resident opt-in must be 1")
        root = Path(__file__).resolve().parents[2] / "experiments/RESUMTRACENATIVE5090V2"
        expected_capture = root / "capture"
        capture = os.environ.get("GRPO_LAB_CAPTURE_DIR")
        imports = os.environ.get("GRPO_LAB_V2_IMPORT_DIR")
        if (capture != str(expected_capture) or imports != str(root / "imports")
                or not os.environ.get("INVOCATION_ID")):
            raise RuntimeError("training activation binding differs")
        for path in (expected_capture, Path(imports)):
            info = path.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o700):
                raise RuntimeError("activation directory is not private")
        from vllm30_v2_activation_v5 import activate
        activate()
        if os.environ.get("GRPO_LAB_CAPTURE_DIR") != capture:
            raise RuntimeError("strict training capture was lost")
        # Rebind the frozen hook only in this opted-in service process.
        import vllm30_v2_resident_hook_v5 as hook
        import vllm30_v2_resident_identity_v3 as legacy
        import vllm30_v2_resident_identity_32k_v1 as bounded
        identity_path = Path(bounded.__file__).resolve()
        identity_sha = hashlib.sha256(identity_path.read_bytes()).hexdigest()
        if (identity_sha != "001d9c19ce686d20eadb489288a10223bd85eb3065fc18e74a0208862ca59da8"
                or hook.capture_base_resident is not legacy.capture_base_resident
                or hook.capture_after_request is not legacy.capture_after_request):
            raise RuntimeError("32k resident binding source or original hook differs")
        hook.capture_base_resident = bounded.capture_base_resident
        hook.capture_after_request = bounded.capture_after_request
        hook.ResidentGuardError = bounded.ResidentGuardError
        row = {"schema_version": 1, "event": "training_capture_retained_after_activation",
               "pid": os.getpid(), "invocation_id": os.environ["INVOCATION_ID"],
               "activation_capture_dir": capture, "strict_capture_env_present": True,
               "resident_identity_module": bounded.__name__,
               "resident_identity_source_sha256": identity_sha,
               "max_model_len": 32768,
               "base_and_post_request_bound": (
                   hook.capture_base_resident is bounded.capture_base_resident
                   and hook.capture_after_request is bounded.capture_after_request)}
        raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        output = Path(imports) / f"training-scope-{os.getpid()}.json"
        fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        from native_autoregressive_trace_namespace_v2 import configure
        configure()
        from native_autoregressive_trace_bridge_v1 import install as install_trace_bridge
        from native_autoregressive_trace_witness_v2 import install as install_trace_witness
        install_trace_bridge()
        install_trace_witness()
        from native_autoregressive_trace_provenance_v1 import install as install_trace_provenance
        install_trace_provenance()
        from compiled93_first_divergence_observer_v3 import install as install_divergence_observer
        install_divergence_observer(os.environ['GRPO_LAB_COMPILED_FIRST_DIVERGENCE_CONFIG'])
    except BaseException as error:
        os.write(2, f"RESUMTRACENATIVE5090V2 training activation failed: {type(error).__name__}: {error}\n".encode())
        os._exit(86)
