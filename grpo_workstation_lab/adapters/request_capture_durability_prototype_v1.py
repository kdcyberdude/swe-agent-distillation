"""Offline, opt-in PP3 durability interface. No installation or GPU imports.

A future source-pinned frontend must call publish_after_drain BEFORE placing the
final RequestOutput in its queue. Actual native/all-three-PP proof remains a
separate mandatory verifier. This module alone cannot qualify an actor.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat

KINDS = ("current-head-raw", "worker", "current-head-worker")
RECORD_KINDS = ("independently_recomputed_native_current_head", "worker_step",
                "actual_committed_independent_current_head")
SOURCE = Path(__file__).resolve()
ROOT = SOURCE.parents[2]


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _payload(row):
    # Identical byte encoding to the existing V1 writer.
    return json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n"


def _write(root, name, payload, durable):
    fd = os.open(root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(payload)
            output.flush()
            if durable:
                os.fsync(output.fileno())
    except BaseException:
        (root / name).unlink(missing_ok=True)
        raise


def _read(root, name, sync=False):
    fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_nlink != 1:
            raise ValueError("private regular receipt required")
        payload = source.read()
        if sync:
            os.fsync(source.fileno())
        return payload


def _sync_dir(root):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Binding:
    manifest_path: str
    manifest_sha256: str
    native_request_id: str
    request_nonce: str
    worker_pid: int
    worker_nonce: str
    invocation_id: str
    max_actions: int
    pp_rank: int = 2

    @property
    def root(self):
        return Path(self.manifest_path).parent / "capture"

    @property
    def digest(self):
        return _sha(self.native_request_id.encode())[:24]

    def validate(self):
        manifest = Path(self.manifest_path)
        if (not manifest.is_absolute() or manifest.name != "manifest.json" or manifest.is_symlink()
                or self.root.is_symlink() or not self.root.is_dir() or self.root.stat().st_mode & 0o077):
            raise ValueError("absolute admitted manifest and private capture directory required")
        row = json.loads(manifest.read_bytes())
        if (_sha(manifest.read_bytes()) != self.manifest_sha256 or row.get("root_authorized_once") is not True
                or row.get("id") != manifest.parent.name
                or row.get("source_sha256", {}).get(str(SOURCE.relative_to(ROOT))) != _sha(SOURCE.read_bytes())):
            raise ValueError("exact root-admitted manifest and prototype source pin required")
        if (not isinstance(self.native_request_id, str) or not self.native_request_id
                or self.native_request_id.startswith("_warmup") or self.pp_rank != 2
                or type(self.worker_pid) is not int or self.worker_pid <= 0
                or type(self.max_actions) is not int or not 1 <= self.max_actions <= 32768
                or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{16,64}", value)
                       for value in (self.request_nonce, self.worker_nonce, self.invocation_id))):
            raise ValueError("registered external PP2 owner, fresh nonces and bounded count required")

    def marker(self):
        return {"kind": "registered_request_capture_durability_prototype_v1", "schema_version": 1,
                "binding": asdict(self), "source_sha256": _sha(SOURCE.read_bytes())}


def register_worker(binding):
    """Call only after original ordinary AND CURRENT registration succeed."""
    binding.validate()
    if os.getpid() != binding.worker_pid:
        raise ValueError("registration must originate in exact last-PP worker")
    _write(binding.root, f"durability-register-{binding.digest}.json", _payload(binding.marker()), True)
    try:
        _sync_dir(binding.root)
    except BaseException:
        (binding.root / f"durability-register-{binding.digest}.json").unlink(missing_ok=True)
        raise
    return RegisteredWriter(binding)


class RegisteredWriter:
    """Worker-local capability; callers use the old writer for every other path."""
    def __init__(self, binding):
        binding.validate()
        if (os.getpid() != binding.worker_pid
                or json.loads(_read(binding.root, f"durability-register-{binding.digest}.json")) != binding.marker()):
            raise ValueError("worker writer requires exact durable registration")
        self.binding = binding

    def write(self, kind, native_id, position, receipt):
        binding = self.binding
        if (kind not in KINDS or native_id != binding.native_request_id or os.getpid() != binding.worker_pid
                or type(position) is not int or not 0 <= position < binding.max_actions
                or receipt.get("native_request_id") != native_id or receipt.get("pid") != binding.worker_pid
                or receipt.get("position") != position or receipt.get("kind") != RECORD_KINDS[KINDS.index(kind)]):
            raise ValueError("only exact registered raw/worker/committed rows may defer sync")
        name = f"{kind}-{binding.worker_pid}-{binding.digest}-{position}.json"
        _write(binding.root, name, _payload(receipt), False)
        return name


def _receipt_set(binding, ids, sync):
    if not ids or len(ids) > binding.max_actions or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("exact bounded cumulative generated IDs required")
    expected = {f"{kind}-{binding.worker_pid}-{binding.digest}-{position}.json"
                for position in range(len(ids)) for kind in KINDS}
    # Enumeration detects extras; qualification reads only deterministic names.
    suffix = re.compile(r"^.+-[0-9]+-" + binding.digest + r"-[0-9]+\.json$")
    observed = {name for name in os.listdir(binding.root) if suffix.fullmatch(name) and not name.startswith("terminal-")}
    if observed != expected:
        raise ValueError("exact three-per-action receipt set required; missing or extra rows")
    hashes = {}
    for position, token in enumerate(ids):
        rows = []
        for kind, record_kind in zip(KINDS, RECORD_KINDS, strict=True):
            name = f"{kind}-{binding.worker_pid}-{binding.digest}-{position}.json"
            payload = _read(binding.root, name, sync)
            row = json.loads(payload)
            if (row.get("native_request_id") != binding.native_request_id or row.get("pid") != binding.worker_pid
                    or row.get("position") != position or row.get("kind") != record_kind
                    or row.get("sampled_token_id" if kind == "worker" else "selected_token_id") != token):
                raise ValueError("request/owner/position/action differs")
            hashes[name] = _sha(payload)
            rows.append(row)
        raw_name = f"current-head-raw-{binding.worker_pid}-{binding.digest}-{position}.json"
        if rows[2].get("raw_current_receipt") != raw_name or rows[2].get("raw_current_receipt_sha256") != hashes[raw_name]:
            raise ValueError("committed raw receipt bytes differ")
    return _sha(_payload(hashes))


def drain_before_terminal(binding, ids, finish_reason):
    """Frontend: durable cross-process drain before original terminal/queue."""
    binding.validate()
    if finish_reason not in ("stop", "length"):
        raise ValueError("failed or incomplete completion cannot qualify")
    registration = json.loads(_read(binding.root, f"durability-register-{binding.digest}.json"))
    if registration != binding.marker():
        raise ValueError("exact source-bound full native ID/nonce/PP2 registration required")
    receipt_sha = _receipt_set(binding, ids, True)
    _sync_dir(binding.root)
    row = {"kind": "successful_request_capture_drain_prototype_v1", "schema_version": 1,
           "registration_sha256": _sha(_payload(registration)), "binding": asdict(binding),
           "source_sha256": _sha(SOURCE.read_bytes()), "finish_reason": finish_reason,
           "generated_token_ids_sha256": _sha(_payload(ids)), "action_count": len(ids),
           "record_count": 3 * len(ids), "receipt_set_sha256": receipt_sha,
           "all_expected_files_fsynced": True, "capture_directory_fsynced": True}
    name = f"durability-drain-{binding.digest}.json"
    _write(binding.root, name, _payload(row), True)
    try:
        _sync_dir(binding.root)
    except BaseException:
        (binding.root / name).unlink(missing_ok=True)
        raise
    return row


def publish_after_drain(binding, ids, finish_reason, original_terminal, final_queue_put):
    """Offline ordering interface; actual vLLM call-site wiring is UNIMPLEMENTED."""
    drain = drain_before_terminal(binding, ids, finish_reason)
    terminal = original_terminal()
    final_queue_put()
    return drain, terminal


def verify_drain(binding, ids, finish_reason):
    """Additional mandatory gate, NEVER a replacement for native/all3 proof."""
    binding.validate()
    row = json.loads(_read(binding.root, f"durability-drain-{binding.digest}.json"))
    registration = _read(binding.root, f"durability-register-{binding.digest}.json")
    if (json.loads(registration) != binding.marker() or row.get("binding") != asdict(binding)
            or row.get("source_sha256") != _sha(SOURCE.read_bytes())
            or row.get("kind") != "successful_request_capture_drain_prototype_v1" or row.get("schema_version") != 1
            or row.get("registration_sha256") != _sha(registration)
            or finish_reason not in ("stop", "length") or row.get("finish_reason") != finish_reason
            or row.get("generated_token_ids_sha256") != _sha(_payload(ids))
            or row.get("action_count") != len(ids) or row.get("record_count") != 3 * len(ids)
            or row.get("all_expected_files_fsynced") is not True or row.get("capture_directory_fsynced") is not True
            or row.get("receipt_set_sha256") != _receipt_set(binding, ids, False)):
        raise ValueError("complete successful original byte-bound drain required")
    return row
