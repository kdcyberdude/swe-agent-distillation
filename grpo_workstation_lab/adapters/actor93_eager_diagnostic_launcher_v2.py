"""Fresh V2 owner namespace; require every observer directory before execution."""
import hashlib
import json
import os
import stat
import sys
from types import FunctionType
import actor93_eager_diagnostic_launcher_v1 as original
from actor93_eager_diagnostic_tmp_v2 import TMP, check_tmp_path, create_tmp

for _name, _value in original.__dict__.items():
    if not _name.startswith('__') and _name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[_name] = _value
EXPERIMENT_ID = 'ACTOR93EAGERDIAGV2'
UNIT = 'grpo-lab-actor93eagerdiagv2.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'actor93_eager_diagnostic_activation_site_v2'
PINNED_SHA256 = {**original.PINNED_SHA256,
    'grpo_workstation_lab/adapters/actor93_eager_diagnostic_tmp_v2.py': '0fee181a4be57fe78f4ae9e4feb7d4d9575eac9a6c982886a8b3eb949d007112',
    'grpo_workstation_lab/adapters/actor93_eager_diagnostic_activation_site_v2/sitecustomize.py': 'f3d25d35423b7bff575a3aa37d27bc9c7656b9622d876bd7f756b6f90dbe3f1b',
    'grpo_workstation_lab/adapters/actor93_eager_diagnostic_launcher_v1.py': 'cfe56954cd09f67d162415db996e2a6dcd5d34856e5ea83342c6f1dc8fc6dbee'}
for _name, _value in original.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is original.__dict__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound
_frozen_main, _frozen_plan = main, plan


def required_private_directories():
    return (ARTIFACT, ARTIFACT / 'head_row_observer', ARTIFACT / 'geometry_trace')


def require_private_directories():
    for path in required_private_directories():
        info = path.lstat()
        if path.is_symlink() or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise RuntimeError('Required eager observer directory is not private: ' + str(path))
    path = ARTIFACT / 'head_row_observer/config.json'
    info = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
        raise RuntimeError('Root observer config is not private')
    raw = path.read_bytes(); config = json.loads(raw)
    if os.environ.get('GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG') != str(path) or hashlib.sha256(raw).hexdigest() != os.environ.get('GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256'):
        raise RuntimeError('Root observer configuration bytes/path differ')
    if config['unit'] != UNIT or config['output_directory'] != str(path.parent) or config['arming_path'] != str(path.parent / 'arm.json') or config['geometry_trace_directory'] != str(ARTIFACT / 'geometry_trace'):
        raise RuntimeError('Eager V2 observer directory/unit binding differs')


def plan():
    return {**_frozen_plan(), 'private_directories_required_before_execute': [str(p) for p in required_private_directories()],
        'unchanged_head_and_geometry_observer_modules': ['actor93_eager_head_observer_v1', 'actor93_eager_geometry_observer_v1']}


def main():
    if '--execute' in sys.argv:
        require_parent_lease()
        require_private_directories()
    return _frozen_main()


if __name__ == '__main__': main()
