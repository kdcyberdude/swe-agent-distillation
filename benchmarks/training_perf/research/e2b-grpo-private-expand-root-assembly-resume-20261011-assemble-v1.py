"""Default-off root CPU assembly. Never launches an actor or acquires leases."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'e2b-grpo-private-expand-root-assembly-resume-20261011-'
ACTOR = 'e2b-grpo-private-expand-actor-resume-20261011-'
PREP = dict(path=str(H / (ACTOR + 'preparation-v1.json')), bytes=102582,
    sha256='8df8ac647cee769695cd395d5dd5fb31bac0792e975d91d5af6b8dc2a487b4dc')
REVIEW = dict(path=str(H / 'e2b-grpo-private-expand-actor-independent-resume-20261011-review-v1.json'), bytes=30116,
    sha256='1051f3cba7cdc0e594d06697d0760dc459a8253826139b922caee0560da02c8e')
IDENTITY = dict(path=str(H / 'e2b-grpo-root-currentboot-identity-resume-20261011-result-v1.json'), bytes=1264,
    sha256='272bf323f4db090babcd980dcb30a4facdd8b9b657992b466a9886cdd7b92584')
INTERPRETER_IDENTITY = dict(path=str(H / 'e2b-grpo-root-currentboot-interpreter-resume-20261011-result-v1.json'), bytes=612,
    sha256='acecd1860e212a987bc5349ef1059201c20998ef7aee853a1adfd40482ee39d3')
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
INTERPRETER = str(ROOT / 'benchmarks/.venv/bin/python')
OUTPUTS = {k: str(H / (PREFIX + suffix)) for k, suffix in
    [('packet', 'root-packet-v1.json'), ('authority', 'root-authority-v1.json'),
     ('plan', 'root-plan-v1.json'), ('manifest', 'root-manifest-v1.json'), ('result', 'root-result-v1.json')]}
FUTURE_COST = dict(CPU_threads=1, RAM_bytes=2**30, wall_seconds=120,
    source_metadata_read_cap_bytes=64*2**20, single_source_cap_bytes=32*2**20,
    GPU_calls=0, framework_imports=0, model_header_adapter_DSO_trace_archive_bytes=0,
    actual_payload_hash_passes=0, create_only_outputs=True)


def require(ok, message):
    if not ok: raise ValueError(message)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def ref(path, value):
    raw = encoded(value)
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def same_stat(path):
    st = Path(path).stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def construct(prep, review, identity, original, dispatch, interpreter_identity, context, input_refs):
    """Pure construction; current evidence and I/O are supplied explicitly."""
    require(review['source_review_passed'] is True and review['blockers'] == []
        and review['preparation'] == PREP and review['reviewed_source_sha256'] == prep['source_sha256'],
        'Exact published independent 126-source review')
    require(len(prep['source_sha256']) == 126 and context['source_sha256'] == prep['source_sha256'],
        'All current published software sources independently hashed')
    require(identity['schema'] == 'e2b_root_currentboot_checkpoint_adapter_full_identity_v1'
        and identity['passed'] is True and identity['fd_and_path_stats_unchanged'] is True
        and identity['boot_id'] == context['boot_id'], 'Earned current-boot full identity; no old mount authority')
    model, adapter = identity['model'], identity['adapter']
    require(model['path'] == original['checkpoint_identity']['path']
        and model['bytes'] == original['checkpoint_identity']['bytes']
        and model['sha256'] == original['full_checkpoint_sha256'] == original['identity']['base_checkpoint_sha256']
        and model['header_sha256'] == original['checkpoint_identity']['header_sha256']
        and adapter['path'] == original['initial_adapter']['path']
        and adapter['sha256'] == original['identity']['adapter_sha256']
        and model['stat'] == context['model_stat'] and adapter['stat'] == context['adapter_stat'],
        'Same checkpoint/header/nonzero adapter and exact current stats')
    require(dispatch['schema'] == 'e2b_private_expand_fresh_root_dispatch_v1'
        and dispatch['root_authorized_once'] is True and dispatch['boot_id'] == context['boot_id']
        and dispatch['GPU0_UUID'] == UUID and dispatch['identity_receipt'] == IDENTITY
        and dispatch['header_authority'] == IDENTITY and dispatch['model_stat'] == model['stat']
        and dispatch['adapter_stat'] == adapter['stat']
        and 0 <= context['monotonic_ns'] - dispatch['observed_monotonic_ns'] <= 60*10**9,
        'Fresh root-owned dispatch, model stat, original header authority and exact GPU0')
    queue = dispatch['queue_snapshot']
    require(queue['availability'] == {str(i): ['free', False] for i in range(6)}
        and queue['running'] == queue['pending'] == queue['orphaned_jobs'] == []
        and queue['paused'] is False and queue['sensing_error'] is None,
        'Fresh all-six lease-aware free queue; no concurrent owned job')
    owners = dispatch['allowed_external_owners']
    require(type(owners) is list and len(owners) <= 1, 'Only exact live Xorg owner or empty set')
    keys = {'pid', 'start_ticks', 'UID', 'boot_id', 'argv_sha256', 'cwd', 'exe'}
    for row in owners:
        require(row['gpu'] == 0 and row['pid'] == 5383 and row['type'] == 'G'
            and set(row['identity']) == keys and row['identity']['pid'] == row['pid']
            and row['identity']['boot_id'] == context['boot_id'] and Path(row['identity']['exe']).name == 'Xorg'
            and row['compute_uuids'] == [] and dispatch['process_identities'][str(row['pid'])] == row['identity'],
            'Truthful current Xorg G process epoch; never impersonate a compute owner')
    snapshot = dispatch['owner_snapshot']['gpus']
    require(len(snapshot) == 1 and snapshot[0]['index'] == 0 and snapshot[0]['uuid'] == UUID
        and snapshot[0]['owners'] == [dict(pid=r['pid'], type='G') for r in owners]
        and dispatch['process_identities'] == {str(r['pid']): r['identity'] for r in owners},
        'Exact current GPU0 owner/proc set')
    compute = dispatch['compute_snapshot']['rows']
    require(type(compute) is list and not any(r['uuid'] == UUID or r['pid'] in {o['pid'] for o in owners}
        for r in compute), 'Fresh compute join excludes foreign GPU0 CUDA and Xorg CUDA')
    interp = dispatch['interpreter']
    require(interp['path'] == INTERPRETER and interp['realpath'] == context['interpreter_realpath']
        and interp['stat'] == context['interpreter_stat']
        and interp['identity_receipt'] == INTERPRETER_IDENTITY
        and interpreter_identity['schema'] == 'root_currentboot_interpreter_full_identity_v1'
        and interpreter_identity['passed'] is True
        and interpreter_identity['path'] == interp['path'] and interpreter_identity['realpath'] == interp['realpath']
        and interpreter_identity['stat'] == interp['stat'] and interpreter_identity['boot_id'] == context['boot_id']
        and interpreter_identity['FD_path_stat_unchanged'] is True
        and isinstance(interpreter_identity['sha256'], str) and len(interpreter_identity['sha256']) == 64,
        'Exact fresh interpreter FD/path identity; binary payload is never read by assembly')
    lease = dispatch['lease_admission']
    require(lease['GPU0_UUID'] == UUID and lease['queue_acquires_original_leases'] is True
        and lease['worker_inherited_lease_FD_guard_retained'] is True
        and lease['queue_provider'] == dict(path=str(ROOT/'benchmarks/training_perf/gpu_queue.py'),
            sha256=prep['source_sha256'][str(ROOT/'benchmarks/training_perf/gpu_queue.py')])
        and lease['actor_provider'] == dict(path=str(H/'e2b_actor_density_v1.py'),
            sha256=prep['source_sha256'][str(H/'e2b_actor_density_v1.py')]),
        'Original queue lease admission and mandatory inherited FD guard; no lease issued here')
    require(dispatch['port'] == dict(host='127.0.0.1', port=18080, available=True)
        and original['actor']['endpoint'] == 'http://127.0.0.1:18080/v1'
        and dispatch['disk_headroom_bytes'] >= 4*2**30 and dispatch['no_service_started'] is True,
        'Original free actor port, disk headroom and source-only admission')
    packet = copy.deepcopy(original)
    packet['graphics_session'] = None
    packet['checkpoint_identity']['stat'] = model['stat'][:]
    packet['actor']['checkpoint_identity']['stat'] = model['stat'][:]
    restored = copy.deepcopy(packet)
    restored['graphics_session'] = original['graphics_session']
    restored['checkpoint_identity']['stat'] = original['checkpoint_identity']['stat']
    restored['actor']['checkpoint_identity']['stat'] = original['actor']['checkpoint_identity']['stat']
    require(restored == original and packet['checkpoint_identity'] == packet['actor']['checkpoint_identity'],
        'Whole packet inverse permits exactly graphics null and both mount stat bindings')
    packet_ref = ref(OUTPUTS['packet'], packet)
    authority = copy.deepcopy(prep['current_root_authority_skeleton'])
    authority.update(root_authorized_once=True, source_review_passed=True, boot_id=context['boot_id'],
        source_preparation=PREP, actor_packet=packet_ref, graphics_session=None,
        current_checkpoint_and_adapter_authority_complete=True, current_GPU0_lease_and_owner_admission_complete=True,
        allowed_external_owners=owners, checkpoint_identity=packet['checkpoint_identity'],
        software_source_sha256=prep['source_sha256'], independent_actor_review=REVIEW,
        current_boot_identity=IDENTITY, fresh_dispatch=input_refs['dispatch'],
        interpreter_identity=interp['identity_receipt'], root_decision=input_refs['decision'], root_cost=input_refs['cost'],
        original_model_header_preflight_retained=True,
        lease_scope='Root queue admission only; original LAB/GPU exclusive FD leases are acquired by queue and checked by actor at launch',
        actual_actor_runtime_earned=False, performance_qualified=False, quality_qualified=False, whole_cycle_qualified=False)
    authority_ref = ref(OUTPUTS['authority'], authority)
    plan = copy.deepcopy(prep['root_plan_skeleton'])
    plan.update(dispatch_admitted=True, default_off=False, source_preparation=PREP,
        source_sha256={**prep['source_sha256'], PREP['path']: PREP['sha256']}, current_root_authority=authority_ref,
        original_eight_request_packet=packet_ref, graphics_session=None, allowed_external_owners=owners)
    require(len(plan['source_sha256']) == 127, 'Exact 127-source actor plan; no helper keys appended')
    plan_ref = ref(OUTPUTS['plan'], plan)
    manifest = copy.deepcopy(prep['queue_proposal'])
    manifest.update(command=[INTERPRETER, str(H/(ACTOR+'worker-v1.py')), '--run', '--plan', plan_ref['path'],
        '--plan-sha', plan_ref['sha256'], '--output', '{output}'],
        source_sha256={**plan['source_sha256'], **{r['path']: r['sha256'] for r in
            [packet_ref, authority_ref, plan_ref, REVIEW, IDENTITY, *input_refs.values()]}},
        decision='Original native/private registered expand graph1 actor screen; complete constructor/profile/capture eligibility held; no GRPO cycle or quality promotion',
        worker_threads=1, queue_parent_math_threads=1, frozen_actor_math_threads=2,
        current_boot_id=context['boot_id'], assembly_provenance=input_refs,
        original_active_owner_allowlist='Exact fresh Xorg G PID5383 or empty; reject any foreign GPU0 CUDA',
        dispatch_requires_fresh_owner_and_queue_recheck=True)
    return dict(packet=packet, authority=authority, plan=plan, manifest=manifest)


class Reads:
    def __init__(self): self.bytes = 0
    def raw(self, name):
        path = Path(name)
        require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
            and path.is_relative_to(ROOT) and path.is_file(), 'Canonical regular local source/metadata')
        before = same_stat(path); size = before[2]
        require(size <= 32*2**20 and self.bytes + size <= 64*2**20, 'Declared root source/metadata read caps before open')
        chunks = []
        with path.open('rb') as f:
            require([os.fstat(f.fileno()).st_dev, os.fstat(f.fileno()).st_ino,
                os.fstat(f.fileno()).st_size, os.fstat(f.fileno()).st_mtime_ns] == before, 'Stable opened source FD')
            while True:
                b = f.read(1024*1024)
                if not b: break
                self.bytes += len(b); require(self.bytes <= 64*2**20, 'Actual root aggregate read cap')
                chunks.append(b)
        raw = b''.join(chunks)
        require(len(raw) == size and same_stat(path) == before, 'Stable complete source read')
        return raw
    def metadata(self, item):
        raw = self.raw(item['path'])
        require(len(raw) == item['bytes'] and hashlib.sha256(raw).hexdigest() == item['sha256'], 'Exact metadata SHA/size')
        value = json.loads(raw); require(type(value) is dict, 'Metadata object'); return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true')
    for key in ('decision', 'cost', 'dispatch'):
        parser.add_argument('--'+key); parser.add_argument('--'+key+'-sha')
    args = parser.parse_args()
    if not args.assemble:
        require(all(getattr(args, k) is None for k in vars(args) if k != 'assemble'), 'Default-off accepts no admission inputs')
        print(json.dumps(dict(default_off=True, outputs_created=0, GPU_calls=0, framework_imports=0))); return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1,
        'Root CPU-only single-core assembly')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')), 'Math threads1')
    require(all(not Path(p).exists() and not Path(p).is_symlink() for p in OUTPUTS.values()), 'Every output fresh before admission')
    reads = Reads(); refs = {}
    for k in ('decision', 'cost', 'dispatch'):
        path, sha = getattr(args, k), getattr(args, k+'_sha')
        require(path and sha and Path(path).is_absolute(), 'Explicit absolute pinned '+k)
        refs[k] = dict(path=path, bytes=Path(path).stat().st_size, sha256=sha)
    decision, cost, dispatch = [reads.metadata(refs[k]) for k in ('decision','cost','dispatch')]
    script_raw = reads.raw(str(Path(__file__).resolve()))
    refs['assembly_script'] = dict(path=str(Path(__file__).resolve()), bytes=len(script_raw), sha256=hashlib.sha256(script_raw).hexdigest())
    require(decision['schema'] == 'e2b_private_expand_root_assembly_decision_v1'
        and decision['root_authorized_once'] is True and decision['assembly_script'] == refs['assembly_script']
        and decision['source_preparation'] == PREP and decision['independent_actor_review'] == REVIEW
        and decision['identity_receipt'] == IDENTITY and decision['outputs'] == OUTPUTS
        and decision['cost'] == refs['cost'] and decision['fresh_dispatch'] == refs['dispatch'], 'Inspectable exact root decision')
    require(cost['schema'] == 'e2b_private_expand_actual_root_assembly_cost_v1'
        and cost['budget'] == FUTURE_COST, 'Separately admitted future CPU-only cost')
    refs['independent_assembly_review'] = decision['independent_assembly_review']
    assembly_review = reads.metadata(refs['independent_assembly_review'])
    require(assembly_review['source_review_passed'] is True and assembly_review['blockers'] == []
        and assembly_review['reviewed_source_sha256'][refs['assembly_script']['path']] == refs['assembly_script']['sha256'],
        'Independent exact helper source review before root assembly')
    prep, review, identity = [reads.metadata(r) for r in (PREP, REVIEW, IDENTITY)]
    require(all(assembly_review['reviewed_source_sha256'].get(k) == v for k, v in prep['source_sha256'].items()),
        'Independent helper artifact carries every frozen actor provider')
    original = reads.metadata(prep['retained_original_packet'])
    source = {name: hashlib.sha256(reads.raw(name)).hexdigest() for name in prep['source_sha256']}
    interpreter_identity = reads.metadata(dispatch['interpreter']['identity_receipt'])
    context = dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), monotonic_ns=time.monotonic_ns(),
        model_stat=same_stat(identity['model']['path']), adapter_stat=same_stat(identity['adapter']['path']),
        interpreter_realpath=str(Path(INTERPRETER).resolve()), interpreter_stat=same_stat(INTERPRETER), source_sha256=source)
    products = construct(prep, review, identity, original, dispatch, interpreter_identity, context, refs)
    result = dict(schema='e2b_private_expand_actual_root_assembly_result_v1', passed=True, current_boot_id=context['boot_id'],
        outputs={k: ref(OUTPUTS[k], v) for k, v in products.items()}, input_refs=refs,
        actor_source_count=127, logical_source_metadata_bytes=reads.bytes, actual_payload_hash_passes=0,
        GPU_calls=0, framework_imports=0, queue_actions=0, leases_acquired=0, services_started=0,
        runtime_earned=False, performance_qualified=False, quality_qualified=False, whole_cycle_qualified=False)
    products['result'] = result
    for k, value in products.items():
        require(len(encoded(value)) <= 2*2**20, 'Bounded assembled metadata output')
    for k, value in products.items():
        with Path(OUTPUTS[k]).open('xb') as f:
            f.write(encoded(value)); f.flush(); os.fsync(f.fileno())
        Path(OUTPUTS[k]).chmod(0o444)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__': main()
