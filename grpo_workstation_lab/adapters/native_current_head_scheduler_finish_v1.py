"""Handle scheduler-only cancellations without weakening admitted request checks."""
import hashlib
import json
import os
from pathlib import Path
import time

import native_current_density_probe_v1 as source
import vllm30_v2_resident_hook_v5 as frozen

_artifact = None
_manifest_sha256 = None
_before = None
_after = None


def before_request(runner, request, native):
    result = _before(runner, request, native)
    if not hasattr(runner, '_grpo_finish_admitted_ids'):
        runner._grpo_finish_admitted_ids = set()
    source.require(native not in runner._grpo_finish_admitted_ids, 'Native request admission reused')
    runner._grpo_finish_admitted_ids.add(native)
    return result


def after_request_finished(runner, native):
    admitted = getattr(runner, '_grpo_finish_admitted_ids', set())
    if native in admitted:
        return _after(runner, native)  # Exact existing resident/adapter finish and failure behavior.
    record = getattr(runner, '_grpo_resident_identity_v5', None)
    rank = frozen._rank()
    source.require(isinstance(record, dict) and record.get('pid') == os.getpid()
        and record.get('pp_rank') == rank and record.get('boot_id') == frozen._boot_id()
        and record.get('invocation_id') == os.environ.get('INVOCATION_ID')
        and type(native) is str and native.startswith('chatcmpl-') and len(native) > len('chatcmpl-'),
        'Never-admitted finish lost actual resident/process/native identity')
    source.require(native not in runner.req_states.req_id_to_index
        and native not in getattr(runner, '_grpo_v2_requests', {})
        and native not in getattr(getattr(runner, 'sampler', None), '_grpo_current_head_requests', {})
        and getattr(runner, '_grpo_request_id_v5', None) != native
        and getattr(runner, '_grpo_postupdate27_request', {}).get('native_request_id') != native,
        'Untracked finish has evidence of actual worker admission')
    digest = hashlib.sha256(native.encode()).hexdigest()
    directory = frozen._directory()
    source.require(directory == _artifact / 'resident'
        and not (directory / f'request-pp{rank}-{os.getpid()}-{digest}.json').exists(),
        'Never-admitted finish has an actual native request receipt')
    path = directory / f'never-admitted-finish-pp{rank}-{os.getpid()}-{digest}.json'
    row = {'schema_version': 1, 'event': 'scheduler_finish_without_worker_admission',
        'pid': os.getpid(), 'pp_rank': rank, 'boot_id': record['boot_id'],
        'invocation_id': record['invocation_id'], 'native_request_id': native, 'time_ns': time.time_ns(),
        'actor_manifest_sha256': _manifest_sha256, 'worker_admitted': False,
        'request_state_present': False, 'native_request_receipt_present': False,
        'policy_density_or_completion_qualified': False, 'optimizer_admission': False}
    raw = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return row


def install():
    global _artifact, _manifest_sha256, _before, _after
    path = Path(os.environ['GRPO_LAB_CURRENT_HEAD_MANIFEST']).resolve()
    manifest = source.load(path); _artifact = path.parent
    source.require(path.name == 'manifest.json' and _artifact.is_relative_to(source.LAB / 'experiments')
        and manifest['id'] == _artifact.name and manifest.get('root_authorized_once') is True
        and os.environ.get('INVOCATION_ID') and manifest['unit'] in Path('/proc/self/cgroup').read_text()
        and os.environ['GRPO_LAB_V2_RESIDENT_DIR'] == str(_artifact / 'resident')
        and os.environ['GRPO_LAB_V2_IMPORT_DIR'] == str(_artifact / 'imports')
        and manifest['current_head_capture']['enabled'] is True,
        'Exact root-owned current-head finish scope required')
    for pinned in (Path(__file__).resolve(), Path(frozen.__file__).resolve()):
        source.require(manifest['source_sha256'].get(str(pinned.relative_to(source.ROOT))) == source.sha(pinned),
            'Scheduler finish wrapper/original source changed')
    source.require(_before is None and _after is None, 'Scheduler finish wrapper already installed')
    _manifest_sha256 = source.sha(path)
    _before, _after = frozen.before_request, frozen.after_request_finished
    row = {'schema_version': 1, 'event': 'scheduler_finish_wrapper_installed', 'pid': os.getpid(),
        'invocation_id': os.environ['INVOCATION_ID'], 'time_ns': time.time_ns(),
        'actor_manifest_sha256': _manifest_sha256, 'source_sha256': manifest['source_sha256'],
        'original_before': {'module': _before.__module__, 'name': _before.__name__},
        'original_after': {'module': _after.__module__, 'name': _after.__name__},
        'admitted_request_finish_unchanged': True, 'never_admitted_finish_density_qualified': False}
    raw = (json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode()
    descriptor = os.open(_artifact / 'imports' / f'scheduler-finish-{os.getpid()}.json',
        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    frozen.before_request, frozen.after_request_finished = before_request, after_request_finished
