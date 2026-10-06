"""Opt-in all-PP resident and zero-LoRA request receipts for staged vLLM V2."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import time

from vllm30_v2_resident_identity_v3 import (
    ResidentGuardError, VLLM_ROOT, capture_after_request, capture_base_resident,
    require_base_request, write_receipt,
)
from vllm30_v2_natural4_warmup_v1 import classify_request, require_known_warmup_id


def _rank() -> int:
    from vllm.distributed.parallel_state import get_pp_group
    return get_pp_group().rank_in_group


def _directory() -> Path:
    value = os.environ.get("GRPO_LAB_V2_RESIDENT_DIR")
    if not value:
        raise ValueError("resident receipt directory not configured")
    path = Path(value)
    info = path.lstat()
    if (not path.is_absolute() or not stat.S_ISDIR(info.st_mode) or
            info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError("resident receipt directory is not private")
    return path


def _boot_id() -> str:
    from vllm30_v2_activation_v5 import BOOT_ID
    return BOOT_ID


def _class_or_missing(value: object) -> str:
    if value is None:
        return "missing"
    cls = type(value)
    return f"{cls.__module__}.{cls.__name__}"


def _failure(directory: Path, rank: int, runner: object, error: Exception) -> None:
    model = getattr(runner, "model", None)
    language = getattr(model, "language_model", None)
    text = getattr(language, "model", None)
    cfg = getattr(runner, "vllm_config", None)
    quant = getattr(cfg, "quant_config", None)
    row = {"schema_version": 1, "event": "resident_guard_failed",
           "pid": os.getpid(), "pp_rank": rank, "boot_id": _boot_id(),
           "invocation_id": os.environ.get("INVOCATION_ID"),
           "time_ns": time.time_ns(),
           "guard": error.guard if isinstance(error, ResidentGuardError) else "later_resident_guard",
           "error_type": type(error).__name__, "error_message": str(error),
           "expected": error.expected if isinstance(error, ResidentGuardError) else None,
           "observed": error.observed if isinstance(error, ResidentGuardError) else None,
           "observed_classes": {"outer": _class_or_missing(model),
                                "language_model": _class_or_missing(language),
                                "text_model": _class_or_missing(text),
                                "quant_config": _class_or_missing(quant)}}
    raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path = directory / f"guard-failure-pp{rank}-{os.getpid()}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def after_model_load(runner: object) -> dict:
    """Installed load_model insertion: after LoRA wrapper, before model state."""
    directory = _directory()
    if hasattr(runner, "_grpo_resident_identity_v5"):
        raise ValueError("resident witness already recorded")
    rank = _rank()
    try:
        record = capture_base_resident(runner, pp_rank=rank, vllm_root=VLLM_ROOT)
    except Exception as error:
        _failure(directory, rank, runner, error)
        raise
    record["boot_id"] = _boot_id()
    path = write_receipt(directory, rank, record)
    runner._grpo_resident_identity_v5 = record
    runner._grpo_resident_receipt_v5 = str(path)
    return record


def before_request(runner: object, request: object, native_request_id: str) -> dict:
    """Installed new-request insertion: before req_states/lora_state mutation."""
    directory = _directory()
    record = getattr(runner, "_grpo_resident_identity_v5", None)
    if (not isinstance(record, dict) or record.get("pid") != os.getpid() or
            record.get("pp_rank") != _rank() or
            record.get("boot_id") != _boot_id() or
            record.get("invocation_id") != os.environ.get("INVOCATION_ID")):
        raise ValueError("resident witness missing or process identity changed")
    require_base_request(request)
    if runner.lora_manager.list_adapters():
        raise ValueError("adapter became loaded after resident witness")
    if (not isinstance(native_request_id, str) or not native_request_id or
            getattr(request, "req_id", None) != native_request_id):
        raise ValueError("native request identity differs")
    if classify_request(request):
        if getattr(runner, "_grpo_v5_warmup_registered", False):
            raise ValueError("duplicate internal sampler warmup")
        runner._grpo_v5_warmup_registered = True
        runner._grpo_v5_warmup_pending = {native_request_id}
        return {"event": "internal_sampler_warmup", "native_request_id": native_request_id}
    ids = getattr(request, "prompt_token_ids", None)
    if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
        raise ValueError("exact request prompt IDs missing")
    encoded_ids = json.dumps(ids, separators=(",", ":")).encode()
    request_digest = hashlib.sha256(native_request_id.encode()).hexdigest()
    resident_raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    row = {"schema_version": 1, "event": "zero_adapter_request_registered",
           "pid": os.getpid(), "boot_id": record["boot_id"],
           "time_ns": time.time_ns(),
           "invocation_id": record["invocation_id"], "pp_rank": record["pp_rank"],
           "native_request_id": native_request_id, "policy_version": "base",
           "lora_request": None, "loaded_lora_adapter_ids": [],
           "prompt_token_count": len(ids),
           "prompt_sha256": hashlib.sha256(encoded_ids).hexdigest(),
           "resident_receipt_sha256": hashlib.sha256(resident_raw + b"\n").hexdigest()}
    path = directory / f"request-pp{record['pp_rank']}-{os.getpid()}-{request_digest}.json"
    raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        if os.write(fd, raw) != len(raw):
            raise OSError("short zero-adapter request receipt write")
        os.fsync(fd)
    finally:
        os.close(fd)
    runner._grpo_request_id_v5 = native_request_id
    runner._grpo_request_receipt_v5 = str(path)
    return row


def after_request_finished(runner: object, native_request_id: str) -> dict:
    """Called once at scheduler completion, before freeing the native request."""
    directory = _directory()
    rank = _rank()
    record = getattr(runner, "_grpo_resident_identity_v5", None)
    pending = getattr(runner, "_grpo_v5_warmup_pending", set())
    if require_known_warmup_id(native_request_id, pending):
        if (not isinstance(record, dict) or rank != record.get("pp_rank") or
                record.get("pid") != os.getpid() or record.get("boot_id") != _boot_id() or
                record.get("invocation_id") != os.environ.get("INVOCATION_ID") or
                runner.lora_manager.list_adapters()):
            raise ValueError("internal warmup finish lost resident/zero-adapter identity")
        try:
            capture_after_request(runner, pp_rank=rank, before=record, vllm_root=VLLM_ROOT)
        except Exception as error:
            _failure(directory, rank, runner, error)
            raise
        pending.remove(native_request_id)
        return {"event": "internal_sampler_warmup_finished", "native_request_id": native_request_id}
    request_path = getattr(runner, "_grpo_request_receipt_v5", None)
    if (not isinstance(record, dict) or rank != record.get("pp_rank") or
            record.get("pid") != os.getpid() or record.get("boot_id") != _boot_id() or
            record.get("invocation_id") != os.environ.get("INVOCATION_ID") or
            getattr(runner, "_grpo_request_id_v5", None) != native_request_id or
            not isinstance(request_path, str) or not native_request_id):
        raise ValueError("post-request native process/request identity differs")
    request = Path(request_path)
    if request.parent != directory or not request.is_file():
        raise ValueError("post-request initial request receipt is missing")
    try:
        after = capture_after_request(runner, pp_rank=rank, before=record,
                                      vllm_root=VLLM_ROOT)
    except Exception as error:
        _failure(directory, rank, runner, error)
        raise
    request_raw = request.read_bytes()
    request_record = json.loads(request_raw)
    if (request_record.get("native_request_id") != native_request_id or
            request_record.get("pid") != os.getpid() or
            request_record.get("boot_id") != record["boot_id"]):
        raise ValueError("post-request request receipt changed")
    resident_raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    row = {"schema_version": 1, "event": "selected_base_unchanged_after_native_finish",
           "pid": os.getpid(), "pp_rank": rank, "boot_id": record["boot_id"],
           "time_ns": time.time_ns(),
           "invocation_id": record["invocation_id"], "native_request_id": native_request_id,
           "policy_version": "base", "loaded_lora_adapter_ids": [],
           "resident_receipt_sha256": hashlib.sha256(resident_raw).hexdigest(),
           "request_receipt_sha256": hashlib.sha256(request_raw).hexdigest(),
           **after}
    request_digest = hashlib.sha256(native_request_id.encode()).hexdigest()
    path = directory / f"post-request-pp{rank}-{os.getpid()}-{request_digest}.json"
    raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return row
