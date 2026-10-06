"""Distinguish V5 activation nonce from independently checked kernel boot UUID."""
import ast
import inspect
from pathlib import Path
import re
from types import FunctionType

import native_current_head_verify_v1 as _previous_verify_v1

for name, value in _previous_verify_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _previous_verify_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _previous_verify_v1.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound


def activation_nonce(artifact, manifest, worker, invocation, resident):
    nonce = resident['boot_id']
    source.require(isinstance(nonce, str) and re.fullmatch('[0-9a-f]{16}', nonce),
        'Typed V5 per-process activation nonce required')
    pid = worker['pid']
    activate = source.load(artifact / 'imports' / f'activate-{pid}-{nonce}.json')
    imported = source.load(artifact / 'imports' / f'import-{pid}-{nonce}-vllm_v1_worker_gpu_model_runner.json')
    activation_source = source.LAB / 'adapters/vllm30_v2_activation_v5.py'
    installed = source.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
    staged = source.LAB / 'adapters/vllm30_v2_capture_staged_v5'
    source.require(manifest['source_sha256'].get(str(activation_source.relative_to(source.ROOT))) == source.sha(activation_source),
        'Actual activation nonce generator source changed')
    common = {'schema_version': 1, 'pid': pid, 'boot_id': nonce, 'invocation_id': invocation, 'vllm_version': '0.30.0'}
    source.require(all(row.get(key) == value for row in (activate, imported) for key, value in common.items())
        and activate['event'] == 'overlay_activated' and imported['event'] == 'module_imported'
        and activate['installed_root'] == str(installed) and activate['staged_root'] == str(staged)
        and imported['module'] == 'vllm.v1.worker.gpu.model_runner'
        and imported['module_file'] == str(staged / 'vllm/v1/worker/gpu/model_runner.py')
        and imported['installed_sha256'] == source.sha(installed / 'vllm/v1/worker/gpu/model_runner.py')
        and imported['staged_sha256'] == source.sha(staged / 'vllm/v1/worker/gpu/model_runner.py')
        and activate['time_ns'] <= imported['time_ns'] <= resident['time_ns'],
        'Actual worker activation/import nonce origin differs')
    return nonce


# Preserve all exact source/model/HTTP/current/commit/all3PP gates. Only the
# native common boot identifier now comes from its independently joined origin.
_tree = ast.parse(inspect.getsource(_previous_verify_v1.verify_call))
_changes = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Dict):
        for index, key in enumerate(node.keys):
            if (isinstance(key, ast.Constant) and key.value == 'boot_id'
                and ast.unparse(node.values[index]) == "proof['boot_id']"):
                node.values[index] = ast.parse('activation_nonce(artifact, manifest, worker, invocation, r)', mode='eval').body
                _changes += 1
source.require(_changes == 1, 'Exactly one native nonce/kernel UUID distinction required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
