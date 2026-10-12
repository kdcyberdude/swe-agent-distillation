"""Default-off current-boot authority binding; original serial K6 lifecycle retained."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-'
ORIGINAL = HERE / 'e2b-grpo-eight-request-resume-20261008-packet-v1.json'
ORIGINAL_SHA = '1b58f8cc210d0199a1f47447c4382e26ce55400012c6fa538d4102214d810e67'
ASSESSMENT = HERE / 'e2b-grpo-original-cycle-learner-next-resume-20261011-report-v1.json'
ASSESSMENT_SHA = '1cea578020f1aeeb27d21794c3bfdf27324cf5363549ebd007a7c8329d4c363e'
PREPARATION = HERE / (PREFIX + 'preparation-v1.json')
LEARNER = HERE / (PREFIX + 'learner-v1.py')
PROCESS_KEYS = ('pid', 'start_ticks', 'UID', 'boot_id', 'argv_sha256', 'cwd', 'exe')
ROOT_OPTIN = 'E2B_ORIGINAL_K6_CURRENT_ROOT_ADMITTED'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(ref):
    path = Path(ref['path'])
    require(path.is_absolute() and path.suffix == '.json' and path.stat().st_size <= 2**21,
            'Bounded absolute authority metadata required')
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) and
            len(raw) == ref['bytes'] and digest(raw) == ref['sha256'], 'Authority metadata identity changed')
    return json.loads(raw)


def original_packet():
    return pinned({'path': str(ORIGINAL), 'bytes': 68684, 'sha256': ORIGINAL_SHA})


def protected(packet):
    value = copy.deepcopy(packet)
    for key in ('source_sha256', 'cycle_id', 'checkpoint_identity', 'graphics_session',
                'current_boot_authority', 'source_preparation', 'endpoint', 'API_server_pid',
                'terminal_directory', 'observer_sha256'):
        value.pop(key, None)
    for key in ('actor_worker_pid', 'adapter_id'):
        value['identity'].pop(key, None)
    overrides = value['actor_overrides']
    require(isinstance(overrides, list) and overrides.count('--worker-extension-cls') == 1,
            'Exactly one original actor observer option required')
    index = overrides.index('--worker-extension-cls') + 1
    require(overrides[index] in ('e2b_reboot_committed_sampler_resume_20261008.CommittedCycleWitness',
                                'e2b_cycle_runtime_witness_v1.CycleWitness'), 'Unchanged committed observer required')
    overrides[index] = 'e2b_cycle_runtime_witness_v1.CycleWitness'
    return value


def owner_set(owners, boot):
    require(isinstance(owners, list), 'Explicit external owner SET required, including empty')
    seen = set()
    for owner in owners:
        require(isinstance(owner, dict) and all(key in owner for key in PROCESS_KEYS) and
                type(owner['pid']) is int and owner['pid'] > 0 and owner['pid'] not in seen and
                owner['boot_id'] == boot and type(owner['start_ticks']) is int and owner['start_ticks'] > 0,
                'Exact unique current-boot process owner required')
        seen.add(owner['pid'])
        if owner['kind'] == 'graphics_only':
            require(owner['compute_uuids'] == [] and owner['allowed_training_graphics_gpus'] and
                    set(owner['allowed_training_graphics_gpus']) <= {0, 2}, 'Graphics-only current owner required')
        else:
            require(owner['kind'] == 'excluded_gpu6_graphics_compute' and
                    owner['allowed_training_graphics_gpus'] == [0] and
                    owner['expected_sole_compute_uuid'] == 'GPU-de4ab831-1ea8-9d1b-1077-336952bb134c' and
                    owner['compute_uuids'] == [owner['expected_sole_compute_uuid']],
                    'Optional original excluded-GPU6 exception only')
    return owners


def authority_gate(packet, authority, content, prep, original, *, boot, now_ns, initial=False):
    require(authority['schema'] == 'e2b_original_K6_current_boot_full_cycle_authority_v1' and
            all(authority[key] is True for key in ('passed', 'source_review_passed', 'root_authorized_once')),
            'Separate root full-cycle authority required')
    require(authority['current_boot_id'] == content['current_boot_id'] == boot and
            content['schema'] == 'e2b_original_K6_current_content_root_join_v1' and content['passed'] is True,
            'Current content authority boot join required')
    issued, expires = authority['issued_wall_time_ns'], authority['valid_until_wall_time_ns']
    require(type(issued) is int and type(expires) is int and issued <= now_ns <= expires and
            0 < expires-issued <= 1260*10**9 and (not initial or now_ns-issued <= 60*10**9),
            'Fresh parent admission and bounded inherited1200s cycle authority required')
    require(authority['original_packet'] == {'path': str(ORIGINAL), 'bytes': 68684, 'sha256': ORIGINAL_SHA}
            and authority['source_preparation'] == packet['source_preparation'], 'Exact original/preparation refs required')
    expected = {**prep['source_sha256'], packet['source_preparation']['path']: packet['source_preparation']['sha256']}
    require(packet['source_sha256'] == authority['source_sha256'] == expected,
            'Exact full published source registry required')
    require(prep['schema'] == 'e2b_original_K6_current_boot_full_cycle_source_preparation_v1' and
            prep['original_packet']['sha256'] == ORIGINAL_SHA and
            protected(packet) == protected(original), 'Original K6/objective/recipe/caps preserved')
    for field in ('independent_source_review', 'root_reference_read_cost', 'current_content_join',
                  'current_owner_review', 'current_density_reuse_review', 'current_interpreter_review'):
        ref = authority[field]
        require(set(ref) == {'path', 'bytes', 'sha256'} and Path(ref['path']).is_absolute() and
                type(ref['bytes']) is int and 0 < ref['bytes'] <= 2**21 and len(ref['sha256']) == 64,
                'Root must separately pin '+field)
    old, current = original['checkpoint_identity'], packet['checkpoint_identity']
    require({key: value for key, value in current.items() if key != 'stat'} ==
            {key: value for key, value in old.items() if key != 'stat'} and
            len(current['stat']) == 4 and current['stat'][1:] == old['stat'][1:],
            'Only checkpoint mount device may be rebound after exact content authority')
    model, adapter = content['model'], content['adapter']
    require(model == {'path': current['path'], 'stat': current['stat'],
                     'header_sha256': current['header_sha256'], 'full_sha256': original['full_checkpoint_sha256']}
            and adapter['path'] == original['initial_adapter']['path'] and
            adapter['full_sha256'] == original['identity']['adapter_sha256'] and len(adapter['stat']) == 4,
            'Same actual full model/header/adapter content required')
    require(content['immutable_full_hash_receipts'] and all(set(ref) == {'path', 'bytes', 'sha256'}
            for ref in content['immutable_full_hash_receipts']), 'Retained full-content authority required; no new hash asserted')
    require(packet['graphics_session'] == owner_set(authority['allowed_external_owners'], boot),
            'Exact root current external owner SET required')
    return content


def construct(authority_ref, authority, content, prep_ref, prep, cycle_id, *, boot, now_ns):
    """Pure root construction; does not issue authority, write files or acquire resources."""
    require(isinstance(cycle_id, str) and re.fullmatch(r'[A-Za-z0-9_-]+', cycle_id),
            'Fresh bounded original cycle ID required')
    original = original_packet()
    require(cycle_id != original['cycle_id'], 'Historical cycle ID cannot be reused')
    packet = copy.deepcopy(original)
    packet.update(cycle_id=cycle_id, current_boot_authority=authority_ref, source_preparation=prep_ref,
                  graphics_session=copy.deepcopy(authority['allowed_external_owners']),
                  source_sha256={**prep['source_sha256'], prep_ref['path']: prep_ref['sha256']})
    packet['checkpoint_identity']['stat'] = list(content['model']['stat'])
    authority_gate(packet, authority, content, prep, original, boot=boot, now_ns=now_ns, initial=True)
    return packet


def current_gate(packet, *, initial=False):
    require(os.environ.get(ROOT_OPTIN) == '1', 'Default off; literal current root opt-in required')
    authority = pinned(packet['current_boot_authority'])
    prep = pinned(packet['source_preparation'])
    content = pinned(authority['current_content_join'])
    result = authority_gate(packet, authority, content, prep, original_packet(),
                            boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                            now_ns=time.time_ns(), initial=initial)
    for descriptor in (result['model'], result['adapter']):
        stat = Path(descriptor['path']).stat()
        require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == descriptor['stat'],
                'Current actual model/adapter path stat changed; payload not rehashed here')
    # The independent review must publish exactly the same actual source map.
    review = pinned(authority['independent_source_review'])
    require(review['source_review_passed'] is True and not review['blockers'] and
            all(review['reviewed_source_sha256'].get(path) == sha for path, sha in prep['source_sha256'].items()),
            'Independent complete current source review required')
    return authority, content


def checkpoint_transition(packet, proof):
    current_gate(packet)
    old, current = proof['checkpoint_identity'], packet['checkpoint_identity']
    return ({key: value for key, value in old.items() if key != 'stat'} ==
            {key: value for key, value in current.items() if key != 'stat'} and old['stat'][1:] == current['stat'][1:])


def tested_checkpoint(packet, checkpoint):
    _, content = current_gate(packet)
    require(checkpoint == original_packet()['actor']['checkpoint_identity'], 'Exact tested actor checkpoint required')
    current = {**checkpoint, 'stat': content['model']['stat']}
    require(current['stat'][1:] == checkpoint['stat'][1:] and current['header_sha256'] == content['model']['header_sha256'],
            'Tested actor content identity changed')
    return current


def owner_transition(packet, proof):
    authority, _ = current_gate(packet)
    # Historical qualification is retained; no historical process is asserted live.
    require(proof['qualified_graphics_session'] == original_packet()['graphics_epoch_rebinding']['previous_qualified_identity'],
            'Original qualified owner evidence lineage changed')
    return packet['graphics_session'] == authority['allowed_external_owners']


def change(code, pairs):
    original = code
    for before, after in pairs:
        require(code.count(before) == 1, 'Unique frozen source seam changed: '+before)
        code = code.replace(before, after)
    inverse = code
    for before, after in reversed(pairs):
        require(inverse.count(after) == 1, 'Unique source inverse required')
        inverse = inverse.replace(after, before)
    require(inverse == original, 'Whole frozen source inverse required')
    return code


def source(name):
    original = original_packet()
    path = HERE / name
    raw = path.read_bytes()
    require(digest(raw) == original['source_sha256'][str(path)], 'Frozen provider changed: '+name)
    return raw.decode()


def preflight_source():
    return change(source('e2b_offpolicy_admission_v1.py'), (
        ("    identity=packet['identity']\n", "    _current_gate(packet)\n    identity=packet['identity']\n"),
        ("packet['checkpoint_identity']==proof['checkpoint_identity']", '_checkpoint_transition(packet, proof)'),
        ("require(isinstance(packet.get('graphics_session'),dict) and bool(packet['graphics_session'])\n        and packet['graphics_session']==proof['qualified_graphics_session'],'Exact qualified graphics envelope required')",
         "require(_owner_transition(packet, proof),'Exact current owner SET with retained qualified lineage required')")))


def packet_gate_source():
    return change(source('e2b_actor_density_v1.py'), (("checkpoint=packet['actor']['checkpoint_identity'];path=Path(checkpoint['path']);stat=path.stat()",
                "checkpoint=_tested_checkpoint(packet['actor']['checkpoint_identity']);path=Path(checkpoint['path']);stat=path.stat()"),))


def external_for(gpu, owner, allowed):
    return next((row for row in allowed if row['pid'] == owner['pid'] and gpu in row['allowed_training_graphics_gpus']), None)


def verified_external(gpu, owner, candidate, identity, compute, original_verified):
    same = all(identity.get(key) == candidate.get(key) for key in PROCESS_KEYS)
    actual = {row['uuid'] for row in compute['rows'] if row['pid'] == candidate['pid']}
    if candidate['kind'] == 'graphics_only':
        return owner['type'] == 'G' and gpu in candidate['allowed_training_graphics_gpus'] and same and not actual
    return original_verified(gpu, owner, candidate, identity, compute)


def owner_source():
    return change(source('e2b_owner_snapshot_v2.py'), (
        ("is_session=graphics_exception is not None and owner['pid']==graphics_exception['pid']", "candidate=_external_for(gpu,owner,graphics_exception);is_session=candidate is not None"),
        ("'graphics_exception':graphics_exception}", "'graphics_exception':candidate}"),
        ("if compute is None:compute=compute_reader();identity=identity_reader(owner['pid'])", "if compute is None:compute=compute_reader()\n                    identity=identity_reader(owner['pid'])"),
        ("passed=verified_graphics(gpu,owner,graphics_exception,identity,compute)", "passed=_verified_external(gpu,owner,candidate,identity,compute)"),
        ("elif owner['type']=='G' and owner['pid'] in graphics[gpu]:continue", "elif False:continue  # Unlisted external graphics owners reject as foreign.")))


def function(code, name, namespace, filename):
    node = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), namespace)
    return namespace[name]


def install(packet):
    current_gate(packet)
    # Install the original committed sampler check before replacing only its admission.
    from e2b_reboot_committed_admission_resume_20261008 import install as committed
    committed()
    import e2b_offpolicy_admission_v1 as admission
    import e2b_offpolicy_learner_v1 as learner
    ns = dict(vars(admission), _current_gate=current_gate, _checkpoint_transition=checkpoint_transition,
              _owner_transition=owner_transition)
    admission.preflight = function(preflight_source(), 'preflight', ns, str(HERE/'e2b_offpolicy_admission_v1.py')+':current-authority')
    learner.preflight = admission.preflight
    return admission, learner


def prepared(packet):
    install(packet)
    import e2b_offpolicy_parent_eight_request_resume_20261008 as basis
    runtime = basis.prepared()
    namespace = runtime.main.__globals__
    old_owner = namespace['owner']
    owner = SimpleNamespace(**vars(old_owner))
    owner.packet_gate = function(packet_gate_source(), 'packet_gate',
        dict(vars(old_owner), _tested_checkpoint=lambda checkpoint: tested_checkpoint(packet, checkpoint)),
        str(HERE/'e2b_actor_density_v1.py')+':current-checkpoint')
    old_evidence = namespace['owner_evidence']
    evidence = SimpleNamespace(**vars(old_evidence))
    evidence.check_owners = function(owner_source(), 'check_owners',
        dict(vars(old_evidence), _external_for=external_for,
             _verified_external=lambda *args: verified_external(*args, old_evidence.verified_graphics)),
        str(HERE/'e2b_owner_snapshot_v2.py')+':current-owner-set')
    namespace.update(owner=owner, owner_evidence=evidence, LEARNER=LEARNER, __file__=str(Path(__file__).resolve()))
    return runtime


def main():
    # Imports/preparation cannot start a collector or learner without root opt-in.
    if not any(flag in sys.argv[1:] for flag in ('--run', '--collector')):
        raise SystemExit('Default off; one root-admitted original serial K6 cycle only')
    require(os.environ.get(ROOT_OPTIN) == '1', 'Literal root full-cycle opt-in required')
    require(sys.argv.count('--packet') == 1, 'One exact packet required')
    packet_path = Path(sys.argv[sys.argv.index('--packet')+1])
    require(packet_path.is_absolute() and packet_path.stat().st_size <= 2**21, 'Absolute bounded packet required')
    packet = json.loads(packet_path.read_text())
    current_gate(packet, initial='--run' in sys.argv)
    prepared(packet).main()


if __name__ == '__main__':
    main()
