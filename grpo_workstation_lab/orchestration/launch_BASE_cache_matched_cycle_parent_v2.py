"""Original matched cycle with Path normalization at its checked-file boundary.

The sealed V1 source/math/worker packet stays intact. Both the ROOT launcher and
its owned coordinator import this wrapper so JSON string links work identically
to Path arguments at the existing SHA verification boundary.
"""
from pathlib import Path

import launch_BASE_cache_matched_cycle_parent_v1 as original

_original_controls = original.c


class _PathControls:
    def __getattr__(self, name):
        return getattr(_original_controls, name)

    def checked(self, path, digest):
        return _original_controls.checked(Path(path), digest)


original.c = _PathControls()
# The original source collector follows this entry's import to the sealed V1.
# The systemd coordinator must re-enter this same boundary wrapper.
original.__file__ = str(Path(__file__).resolve())

for _name, _value in original.__dict__.items():
    if not _name.startswith('__'):
        globals()[_name] = _value


if __name__ == '__main__':
    original.main()
