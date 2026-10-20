"""Preserve the original query observer while avoiding per-step file extension.

The regular file is preallocated with valid zero-work JSONL records. MAP_SHARED
writes retain observations in the kernel page cache even after SIGKILL; no
userspace log buffer or background thread is needed. Existing readers work.
"""
import hashlib
import json
import mmap
from pathlib import Path

from inference_adk_qat_scheduler import ObservedScheduler


class MmapJSONL:
    def __init__(self, path, capacity=128 * 2**20):
        self.path = Path(path)
        header = json.loads(self.path.read_text())
        if header['type'] != 'metadata' or capacity < 512 or capacity % 512:
            raise ValueError('Require one original metadata record and whole512-byte slots')
        header['storage'] = 'preallocated_MAP_SHARED_JSONL'
        header['storage_capacity_bytes'] = capacity
        header['storage_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        raw = (json.dumps(header) + '\n').encode()
        empty = b'{"type":"step","start_ns":0,"end_ns":0}'
        empty += b' ' * (511 - len(empty)) + b'\n'
        # Allocate and populate extents before ADK actor work starts. Unused
        # records are valid zero intervals, outside every measured window.
        with self.path.open('r+b') as stream:
            stream.write(raw)
            for begin in range(0, capacity, 2**20):
                stream.write(empty * (min(2**20, capacity - begin) // 512))
            stream.truncate()
            stream.flush()
            self.mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_WRITE)
        self.offset = len(raw)

    def write(self, text):
        if not text.endswith('\n') or '\n' in text[:-1]:
            raise ValueError('Require one complete JSONL record')
        raw = text[:-1].encode()
        size = ((len(raw) + 1 + 511) // 512) * 512
        if self.offset + size > len(self.mapping):
            # Fail visibly rather than dropping evidence or reporting inflated
            # MFU after losing the observations that define useful work.
            raise RuntimeError('Preallocated query ledger exhausted')
        record = raw + b' ' * (size - len(raw) - 1) + b'\n'
        self.mapping[self.offset:self.offset + size] = record
        self.offset += size
        return len(text)

    def close(self):
        self.mapping.close()


class MmapObservedScheduler(ObservedScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = self._work_log.name
        self._work_log.close()
        self._work_log = MmapJSONL(path)
