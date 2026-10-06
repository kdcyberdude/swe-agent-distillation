"""Fresh ordinary head actor with bounded queue-cancellation finish handling."""
from pathlib import Path
from types import FunctionType

import resume_head_acting_actor_parent_v1 as _head_parent_v1

for name, value in _head_parent_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

IDENT = 'RESUMHEADACTING5090V2'
UNIT = 'grpo-lab-resumheadacting5090v2.service'
OUT = LAB / 'experiments' / IDENT
TMP = Path(f'/tmp/rsgh5090v2-u{os.getuid()}')
SITE = LAB / 'adapters/resume_head_acting_activation_site_v2'


def _finish_successor_literal(value):
    if value == '8035':
        return '8036'
    if value == 8035:
        return 8036
    if value == 7200:
        return 12000
    return value


for name, value in _head_parent_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _head_parent_v1.__dict__:
        code = value.__code__.replace(co_consts=tuple(_finish_successor_literal(item) for item in value.__code__.co_consts))
        bound = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_head_build_v1 = build


def build():
    manifest = _head_build_v1()
    paths = (Path(_head_parent_v1.__file__), _head_parent_v1.SITE / 'sitecustomize.py',
        LAB / 'adapters/native_current_head_scheduler_finish_v1.py',
        LAB / 'tests/test_native_current_head_scheduler_finish_v1.py')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest.update(scheduler_finish_wrapper_enabled=True,
        scheduler_finish_install_receipt='imports/scheduler-finish-<actual-worker-PID>.json',
        scheduler_only_cancellation_density_qualified=False,
        scope='Ordinary all3PP unchanged base head scoring; admitted finishes preserve V5 identity gates, never-admitted scheduler cancellation is explicitly unqualified.')
    assert manifest['resource_request']['timeout_seconds'] == 12000
    assert manifest['actor_argv'][manifest['actor_argv'].index('--port') + 1] == '8036'
    return manifest


if __name__ == '__main__':
    main()
