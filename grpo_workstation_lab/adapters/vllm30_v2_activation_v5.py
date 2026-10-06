"""Opt-in, source-pinned import overlay for the lab's vLLM 0.30 V5 tap.

This runs at Python startup through the adjacent sitecustomize directory. It
only redirects two exact module names; all other vLLM files remain installed.
"""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.metadata
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import time

from vllm30_v2_natural4_warmup_v1 import check_sources

ROOT = Path(__file__).resolve().parents[2]
STAGED = Path(__file__).resolve().parent / "vllm30_v2_capture_staged_v5"
VENV = ROOT / "benchmarks/.venv"
VERSION = "0.30.0"
BOOT_ID = secrets.token_hex(8)
PINNED = {
    "vllm.v1.worker.gpu.model_runner": (
        "vllm/v1/worker/gpu/model_runner.py",
        "174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce",
        "84d58f2755efd8d81a76a3b60482541661a6facb75ce73e278173136e05b41dc",
    ),
    "vllm.v1.engine.output_processor": (
        "vllm/v1/engine/output_processor.py",
        "e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329",
        "18bf47afbca4ab7f89a7465b69c57b0199a49b1302389e56a57db1e4b326f259",
    ),
}
LAB_HELPER_PINS = {
    "vllm30_v2_resident_identity_v3.py":
        "ce8ad151fb169c0391546aec1d16ec743c935138f8323512ec4b0d7dd8c6fcbc",
    "vllm30_v2_resident_hook_v5.py":
        "f598b761290543a55625e6b0cd176fc44ad9d1d73c1a15bb6b63265ed1e9d888",
    "vllm30_v2_capture_tap_v2.py":
        "f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988",
    "vllm30_v2_natural4_warmup_v1.py":
        "714adcd90c033d205a71e7967b7a50ba693f6691fabdb51338602c079f4f219a",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_pins(source_root: Path, stage_root: Path) -> None:
    for name, (relative, original_sha, staged_sha) in PINNED.items():
        for root, expected in ((source_root, original_sha), (stage_root, staged_sha)):
            path = root / relative
            if not path.is_file() or digest(path) != expected:
                raise RuntimeError(f"vLLM V2 source pin differs: {name}: {path}")


def validate_lab_helpers(adapter_root: Path) -> None:
    for name, expected in LAB_HELPER_PINS.items():
        path = adapter_root / name
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"V2 lab helper pin differs: {path}")


def _receipt(directory: Path, filename: str, row: dict) -> None:
    payload = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(directory / filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)


class _PinnedLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, name: str, path: Path, source_root: Path, receipt_dir: Path):
        super().__init__(name, str(path))
        self.source_root = source_root
        self.receipt_dir = receipt_dir

    def get_code(self, fullname):
        # Compile the exact verified bytes; do not trust an existing .pyc file.
        expected = PINNED[fullname][2]
        raw = Path(self.path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError(f"vLLM V2 staged source changed while importing: {fullname}")
        return compile(raw, self.path, "exec")

    def exec_module(self, module):
        try:
            self._exec_pinned(module)
        except BaseException as error:
            # An importer may otherwise catch ImportError and retry an
            # uninstrumented path. End this opted-in interpreter instead.
            os.write(2, f"V2 staged import failed: {type(error).__name__}: {error}\n".encode())
            os._exit(86)

    def _exec_pinned(self, module):
        name = module.__name__
        relative, original_sha, staged_sha = PINNED[name]
        validate_pins(self.source_root, STAGED)
        super().exec_module(module)
        if Path(module.__file__).resolve() != (STAGED / relative).resolve() or digest(STAGED / relative) != staged_sha:
            raise RuntimeError(f"vLLM V2 staged import differs: {name}")
        _receipt(self.receipt_dir, f"import-{os.getpid()}-{BOOT_ID}-{name.replace('.', '_')}.json", {
            "schema_version": 1, "event": "module_imported", "pid": os.getpid(),
            "boot_id": BOOT_ID,
            "module": name, "module_file": str(Path(module.__file__).resolve()),
            "staged_sha256": staged_sha, "installed_sha256": original_sha,
            "vllm_version": VERSION, "time_ns": time.time_ns(),
            "invocation_id": os.environ.get("INVOCATION_ID"),
        })


class _OverlayFinder(importlib.abc.MetaPathFinder):
    def __init__(self, source_root: Path, receipt_dir: Path):
        self.source_root = source_root
        self.receipt_dir = receipt_dir

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in PINNED:
            return None
        relative = PINNED[fullname][0]
        stage_path = STAGED / relative
        loader = _PinnedLoader(fullname, stage_path, self.source_root, self.receipt_dir)
        return importlib.util.spec_from_file_location(fullname, stage_path, loader=loader)


def activate() -> None:
    if Path(sys.prefix).resolve() != VENV.resolve():
        raise RuntimeError("V2 overlay requires the pinned benchmarks virtual environment")
    if importlib.metadata.version("vllm") != VERSION:
        raise RuntimeError("vLLM version differs from pinned 0.30.0")
    package = importlib.util.find_spec("vllm")
    if package is None or package.origin is None:
        raise RuntimeError("installed vLLM package origin unavailable")
    source_root = Path(package.origin).resolve().parent.parent
    if source_root != (VENV / "lib/python3.12/site-packages").resolve():
        raise RuntimeError("vLLM is outside the pinned virtual environment")
    if any(name in sys.modules for name in PINNED):
        raise RuntimeError("target vLLM module imported before V2 overlay")
    if any(isinstance(finder, _OverlayFinder) for finder in sys.meta_path):
        raise RuntimeError("V2 overlay already installed")
    receipt_dir_text = os.environ.get("GRPO_LAB_V2_IMPORT_DIR")
    capture_dir_text = os.environ.get("GRPO_LAB_CAPTURE_DIR")
    resident_dir_text = os.environ.get("GRPO_LAB_V2_RESIDENT_DIR")
    if not receipt_dir_text or not capture_dir_text or not resident_dir_text:
        raise RuntimeError("V2 import, capture, and resident directories are required")
    receipt_dir = Path(receipt_dir_text)
    capture_dir = Path(capture_dir_text)
    resident_dir = Path(resident_dir_text)
    for directory in (receipt_dir, capture_dir, resident_dir):
        info = directory.lstat()
        if (not directory.is_absolute() or not stat.S_ISDIR(info.st_mode) or
                info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700):
            raise RuntimeError(f"invalid V2 lab directory: {directory}")
    validate_pins(source_root, STAGED)
    check_sources(source_root)
    validate_lab_helpers(Path(__file__).resolve().parent)
    sys.meta_path.insert(0, _OverlayFinder(source_root, receipt_dir))
    _receipt(receipt_dir, f"activate-{os.getpid()}-{BOOT_ID}.json", {
        "schema_version": 1, "event": "overlay_activated", "pid": os.getpid(),
        "boot_id": BOOT_ID,
        "python": str(Path(sys.executable).resolve()), "vllm_version": VERSION,
        "installed_root": str(source_root), "staged_root": str(STAGED),
        "lab_helper_sha256": LAB_HELPER_PINS,
        "time_ns": time.time_ns(), "invocation_id": os.environ.get("INVOCATION_ID"),
    })
