"""Unintegrated cache for one source-pinned, process-immutable actor manifest.

Never use for CURRENT/action files. Root must admit the immutable lifetime and
prove a narrow source replacement before this can enter an actor process.
"""
import hashlib
import os
from pathlib import Path
import stat


def identity(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_uid,
            value.st_size, value.st_mtime_ns, value.st_ctime_ns)


class BoundManifestDigest:
    def __init__(self, path, expected_sha256):
        self.path = Path(path).absolute()
        if (len(expected_sha256) != 64
                or any(c not in "0123456789abcdef" for c in expected_sha256)):
            raise ValueError("Require the exact root-pinned manifest SHA256")
        descriptor = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= 1 << 20:
                raise ValueError("Require one bounded regular manifest")
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = os.fstat(stream.fileno())
        if identity(before) != identity(after) or digest != expected_sha256:
            raise ValueError("Manifest changed or does not match its root pin")
        self.original_identity = identity(after)
        self.sha256 = digest
        self.digest()

    def digest(self):
        # Preserve a per-call mutation guard. No result is reused across actors.
        if identity(self.path.stat(follow_symlinks=False)) != self.original_identity:
            raise ValueError("Immutable actor manifest changed during its admitted lifetime")
        return self.sha256
