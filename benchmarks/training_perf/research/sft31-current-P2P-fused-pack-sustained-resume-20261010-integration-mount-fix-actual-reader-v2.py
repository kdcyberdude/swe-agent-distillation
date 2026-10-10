"""Default-off mount-identity successor of the frozen original-six Adam6 reader."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import types

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
BASE_PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'
BASE = H / (BASE_PREFIX + 'actual-reader-v1.py')
BASE_SHA = 'db745824797405f235edbacbb3278d94d78f7afaa41aae43d4c257b2633b50f8'
TRAINING_PLAN = H / (BASE_PREFIX + 'prepare-integration-v1.json')
TRAINING_PLAN_SHA = 'fda4f58a16b95d838d25a2b09123abf733006821a269329716a6bb4dee3b4f9a'
WORKER_SHA = '1e3b4a2210e698b7e3a4189229c081d309aeec1cfebf98f4776702769d19a23d'
CONTROLLER_SHA = 'c8ee574a95e01637be11ab50be4dfe2e4c2cc7b8c12ddbdb789ecec132c8af44'
FRESH = H / 'large-SFT-postrestart-checkpoint-fullhash-20261010-result-v1.json'
FRESH_SHA = 'df6695568dc945c594adeab872235e492bcbc96af9f6ca3aa2a8026680c66cb0'
FAILURE = H / (PREFIX + 'actual-reader-failure-v2.json')


def require(ok, message):
    if not ok: raise ValueError(message)


def compose_provider(reader, name):
    path = H / name
    source = reader.pinned_source(name)
    active = [True]
    def audit(event, args):
        if not active[0] or event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        current = Path(os.fsdecode(args[0])).resolve()
        if current.is_relative_to(H) and current.suffix == '.py':
            reader._provider_bytes += current.stat().st_size
            require(reader._provider_bytes <= reader.COST['metadata_source_bytes'], 'Composed provider source32MiB')
        require(current.suffix not in ('.json', '.safetensors', '.pt', '.pth', '.npy', '.npz'),
            'Module composition reads source only')
    sys.addaudithook(audit)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    provider = types.ModuleType('private_frozen_' + name.replace('-', '_').replace('.', '_'))
    provider.__file__ = str(path)
    try:
        exec(compile(source, str(path), 'exec'), provider.__dict__)
    finally:
        active[0] = False
        sys.dont_write_bytecode = previous
    return provider


def checkpoint_mount(meta, plan):
    refs = plan['checkpoint_mount_prerequisites']
    require(set(refs) == {'fresh_root_fullhash', 'old_fullhash', 'old_ledger', 'new_ledger'},
        'Only four reviewed checkpoint-mount prerequisites')
    require(refs['fresh_root_fullhash']['path'] == str(FRESH)
        and refs['fresh_root_fullhash']['sha256'] == FRESH_SHA, 'Exact root fresh full-byte identity receipt')
    fresh = meta.pinned(refs['fresh_root_fullhash'])
    meta.pinned(refs['old_fullhash'])
    old, new = meta.pinned(refs['old_ledger']), meta.pinned(refs['new_ledger'])
    require(fresh['schema'] == 'root_postrestart_checkpoint_full_identity_v1'
        and all(fresh[key] is True for key in ('passed', 'full_payload_byte_identity_verified',
            'only_stat_device_changed', 'fd_and_path_stats_unchanged'))
        and fresh['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and fresh['full_checkpoint_passes'] == 1 and fresh['qualification_promoted'] is False,
        'Earned current-boot full checkpoint byte identity; no fresh checkpoint payload read')
    expected = json.loads(json.dumps(old))
    require(old['checkpoint_identity']['stat'] == fresh['retained_stat'], 'Original retained ledger stat')
    expected['checkpoint_identity']['stat'][0] = fresh['current_stat'][0]
    training = json.loads(json.dumps(meta.read(TRAINING_PLAN, {'sha256': TRAINING_PLAN_SHA})['checkpoint_identity']))
    require(training['stat'] == fresh['retained_stat'], 'Original retained training checkpoint stat')
    training['stat'] = list(training['stat'])
    training['stat'][0] = fresh['current_stat'][0]
    require(new == expected and plan['checkpoint_identity'] == training
        and refs['new_ledger']['path'] == str(H / (PREFIX + 'ledger-v2.json'))
        and plan['checkpoint_identity']['stat'] == new['checkpoint_identity']['stat'] == fresh['current_stat']
        and new['checkpoint_identity']['bytes'] == fresh['logical_payload_bytes_read']
        and new['checkpoint_identity']['header_sha256'] == fresh['header_SHA256']
        and new['checkpoint_identity']['full_sha256'] is None,
        'Only stat device changes; every ledger math/corpus/objective field remains exact')
    model = Path(fresh['model_path']).stat()
    require([model.st_dev, model.st_ino, model.st_size, model.st_mtime_ns] == fresh['current_stat'],
        'Current checkpoint stat still matches earned full-byte identity')


def load():
    raw = BASE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BASE_SHA, 'Frozen original-six reader provider')
    source = raw.decode()
    seams = [
        (BASE_PREFIX, PREFIX),
        ('sft31_current_P2P_fused_pack_integration_resume_20261010_v1',
            'sft31_current_P2P_fused_pack_integration_mount_fix_resume_20261010_v2'),
        ('61606fff7da6303c01a3448e23070dd7844d39f29f61f8c9dc56d4c405d06a6a', WORKER_SHA),
        ('e82f0e3f87deabf17425da3352d9acca2636e28fe87c0ba3e868a3ee1b3f9447', CONTROLLER_SHA),
        ("('== 118', '== 413')", "('record[\"Work_wait_returned\"] == 118', 'record[\"Work_wait_returned\"] == 413')"),
        ("('== 237\\n            and stats', '== 827\\n            and stats')",
            "('record[\"represented_byte_checks_returned\"] == 237', 'record[\"represented_byte_checks_returned\"] == 827')"),
        ("('== 237\\n            and stats[\"raw_peak_bytes\"]', '== 827\\n            and stats[\"raw_peak_bytes\"]')",
            "('stats[\"raw_gathers_returned\"] == 237', 'stats[\"raw_gathers_returned\"] == 827')"),
        ('source_meta_bytes=128 * 2**20', 'source_meta_bytes=160 * 2**20'),
        ("        require(self.bytes + _provider_bytes + getattr(self, 'source_bytes', 0) <= COST['source_meta_bytes']",
            "        require(self.bytes + _provider_bytes <= COST['metadata_source_bytes'], 'Aggregate metadata/provider32MiB')\n        require(self.bytes + _provider_bytes + getattr(self, 'source_bytes', 0) <= COST['source_meta_bytes']"),
        ("    require(meta.bytes + _provider_bytes + meta.source_bytes + finite['finite_header_source_bytes'] <= COST['source_meta_bytes']",
            "    require(meta.bytes + _provider_bytes + finite['finite_header_source_bytes'] <= COST['metadata_source_bytes'], 'Aggregate metadata/provider/finite-header32MiB')\n    require(meta.bytes + _provider_bytes + meta.source_bytes + finite['finite_header_source_bytes'] <= COST['source_meta_bytes']"),
        ("rank_states=[row['terminal'] for row in finite['fresh_rank_states']],",
            "rank_states=[row['terminal'] for row in finite['fresh_rank_states']], metadata_pins=finite['metadata_pins'],"),
        ("    counts_ns = {'require': require}\n    exec(compile(definition(pinned_source(PREFIX + 'worker-v1.py'), 'counts'), __file__ + ':exact_count_provider', 'exec'), counts_ns)\n    globals()['training_counts'] = counts_ns['counts']",
            "    count_provider = _compose_provider(PREFIX + 'worker-v1.py')\n    globals()['training_counts'] = count_provider.counts"),
        ("    controller_ns = {'require': require, 'math': runtime.math}\n    worker = types.SimpleNamespace(CAP=CAP, counts=training_counts, require=require)\n    controller_ns['worker'] = worker\n    controller_source = pinned_source(PREFIX + 'controller-v1.py')\n    exec(compile(definition(controller_source, 'packed_volume') + '\\n\\n' + definition(controller_source, 'verify_combined'),\n        __file__ + ':unchanged_actual_combined_controller_validator', 'exec'), controller_ns)",
            "    worker = types.SimpleNamespace(CAP=CAP, counts=training_counts, require=require)\n    controller_provider = _compose_provider(PREFIX + 'controller-v1.py')\n    controller_provider.worker = worker\n    controller_ns = vars(controller_provider)")]
    for before, after in seams:
        require(source.count(before) == 1, 'One exact frozen source seam: ' + before[:80])
        source = source.replace(before, after)
    for name in ('worker', 'controller', 'root-admit'):
        require(name + '-v1.py' in source, 'Exact owned V2 provider name')
        source = source.replace(name + '-v1.py', name + '-v2.py')
    for name in ('root-actual-reader-review', 'actual-source-closure', 'actual-runtime-closure',
                 'actual-finite-gate', 'actual-finite-closure'):
        require(name + '-v1.json' in source, 'Exact owned V2 evidence name')
        source = source.replace(name + '-v1.json', name + '-v2.json')
    require('prepare-{mode}-v1.json' in source, 'Exact owned V2 preparation name')
    source = source.replace('prepare-{mode}-v1.json', 'prepare-{mode}-v2.json')
    reader = types.ModuleType('private_mount_fixed_original6_reader')
    reader.__file__ = str(Path(__file__).resolve())
    reader.__dict__['_compose_provider'] = lambda name: compose_provider(reader, name)
    exec(compile(source, __file__ + ':frozen_original6_reader_inverse', 'exec'), reader.__dict__)
    reader._provider_bytes = len(raw)
    original_close = reader.close
    def close(runtime, helpers, source_close, controller, worker, meta, review):
        checkpoint_mount(meta, meta.pinned(review['GPU_AP']))
        return original_close(runtime, helpers, source_close, controller, worker, meta, review)
    reader.close = close
    return reader


def main():
    if '--run' not in sys.argv:
        load().main()
        return
    require(not FAILURE.exists(), 'No repeated invocation after retained failure')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(TimeoutError('External reader deadline')))
    try:
        load().main()
    except BaseException as error:
        signal.alarm(0)
        gate_path = H / (PREFIX + 'actual-finite-gate-v2.json')
        gate_pin = None
        if gate_path.exists() and gate_path.stat().st_size <= 32 * 2**10:
            raw = gate_path.read_bytes()
            gate_pin = dict(path=str(gate_path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        failure = dict(schema='mount_fixed_original6_reader_failure_v1',
            utc=datetime.now(timezone.utc).isoformat(), passed=False,
            exception_type=type(error).__name__, exception=str(error)[:1024],
            retained_finite_gate=gate_pin, payload_bytes_read_unknown_on_exception=True,
            GPU_calls=0, qualification_promoted=False,
            scope='Failure receipt only; a prior tiny finite gate remains separate from bulky export completion.')
        body = (json.dumps(failure, separators=(',', ':'), allow_nan=False) + '\n').encode()
        require(len(body) <= 32 * 2**10, 'Failure receipt32KiB')
        with FAILURE.open('xb') as stream: stream.write(body)
        print(json.dumps(failure))
        raise


if __name__ == '__main__': main()
