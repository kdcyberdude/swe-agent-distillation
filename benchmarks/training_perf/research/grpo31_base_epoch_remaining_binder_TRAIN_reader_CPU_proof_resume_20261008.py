"""Actual-shaped strict TRAIN queue/CPU admission and archive source proof."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

import grpo31_base_epoch_remaining_binder_TRAIN_prepare_v2_resume_20261008 as preparation
import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_v2_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_TRAIN_readout_v2_resume_20261008 as reader

HERE = preparation.HERE
ROOT = preparation.ROOT
CHECKS = []


def check(name, condition):
    if not condition: raise AssertionError(name)
    CHECKS.append({'name': name, 'PASS': True})


def reject(name, call):
    try: call()
    except (ValueError, KeyError, TypeError): check(name, True)
    else: raise AssertionError(name)


def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46}); resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Reader source proof110s'))); signal.alarm(110)
    proof1 = HERE / 'grpo31-base-remaining-independent-TRAIN-collector-resume-20261008-CPU-proof-v1.json'
    base, manifest, cpus = preparation.values(proof1); namespace = reader.prepared(0); GPU = namespace['GPU_PLAN']; prefix = worker.names(0)
    check('clean held metadata contains zero TRAIN earned outcomes', base['completed_attempts_reused'] == 0
        and base['initial_completed_attempts'] == 0 and 'original_completed_rewards_not_repaired' not in base
        and 'prospective_readout_path' not in base and base['numeric_episode_observation_budget']['record_limit'] == 786432
        and base['source_packet']['path'] == str(preparation.prior.PACKET))
    fresh_worker = worker.prepared(0); old_worker = worker.prior.prepared(0)
    check('new worker keeps frozen execute/lifetime/cleanup code and kwdefaults', all(
        fresh_worker[key].__code__ == old_worker[key].__code__
        and fresh_worker[key].__kwdefaults__ == old_worker[key].__kwdefaults__
        for key in ('execute', 'lifetime_gate', 'cleanup_service', 'inspection_safe_drain', 'launch_command', 'runtime_binding')))
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    import gpu_queue
    candidate = dict(manifest, source_sha256=base['source_sha256'])
    gpu_queue.validate(candidate)
    check('held manifest strict actual gpu_queue.validate-compatible current sources', True)
    GPU_review = str(HERE / 'SYNTHETIC_TRAIN_GPU_REVIEW_NO_ACTUAL.json'); GPU_review_sha = digest(GPU_review)
    plan = dict(base, default_off=False, dispatch_admitted=True, root_source_admission={'path': GPU_review, 'sha256': GPU_review_sha},
        source_sha256=dict(base['source_sha256'], **{GPU_review: GPU_review_sha}))
    GPU_sha = digest(plan); mf_path = str(HERE / (prefix + '-manifest-v2.json'))
    job = dict(manifest, dispatch_allowed=True, source_sha256=dict(plan['source_sha256'], **{str(GPU): GPU_sha}))
    mf_sha = digest(job); command = [value.replace('{output}', str(namespace['JOB'] / 'worker')) for value in job['command']]
    inventory = json.loads((ROOT / 'grpo_workstation_lab/inventory/hardware.json').read_text())
    uuids = [inventory['gpus'][i]['uuid'] for i in (2, 3, 4, 5)]
    job_sha = digest(job)
    launch = {'command': command, 'gpus': job['gpus'], 'uuids': uuids, 'environment': {'CUDA_VISIBLE_DEVICES': ','.join(uuids)},
        'job_sha256': job_sha, 'cores': list(range(21)), 'source_sha256': job['source_sha256']}
    receipt = {'exit_code': 0, 'reason': 'completed', 'timed_out': False, 'wall_seconds': 600,
        'command': command, 'gpus': job['gpus'], 'label': namespace['JOB'].name}
    spec = {'GPU_manifest': {'path': mf_path, 'sha256': mf_sha}, 'GPU_admitted_plan': {'path': str(GPU), 'sha256': GPU_sha}}
    table = {str(namespace['JOB'] / 'job.json'): job, str(namespace['JOB'] / 'receipt.json'): receipt,
        str(namespace['JOB'] / 'launch.json'): launch, mf_path: job, str(namespace['MANIFEST_PREP']): manifest,
        str(GPU): plan, str(namespace['GPU_PREP']): base, GPU_review: {'SYNTHETIC_SOURCE_REVIEW_ONLY': True},
        str(ROOT / 'grpo_workstation_lab/inventory/hardware.json'): inventory}
    hashes = dict(job['source_sha256'], **{mf_path: mf_sha, str(namespace['JOB'] / 'job.json'): job_sha})
    hashes.update({str(namespace['JOB'] / 'sources' / value): value for value in job['source_sha256'].values()})
    namespace['read'] = lambda path: table[str(path)]; namespace['sha'] = lambda path: hashes[str(path)]
    archive = namespace['archive_gate']
    check('actual strict archive accepts full synthetic actual-shaped new TRAIN packet', archive(spec)[0] is plan)
    for field, replacement in (('dispatch_admitted', True), ('default_off', False), ('cpu_threads', 20), ('max_ram_gib', 145)):
        previous = job[field]; job[field] = replacement
        reject('archive rejects incorrect actual manifest ' + field, lambda: archive(spec)); job[field] = previous
    for field, replacement in (('exit_code', 1), ('timed_out', True), ('wall_seconds', 3601)):
        previous = receipt[field]; receipt[field] = replacement
        reject('archive rejects failed/unbounded queue ' + field, lambda: archive(spec)); receipt[field] = previous
    previous = job['command'][1]; job['command'][1] = str(Path(worker.prior.__file__).resolve())
    reject('archive rejects superseded worker route', lambda: archive(spec)); job['command'][1] = previous
    previous = plan['completed_attempts_reused']; plan['completed_attempts_reused'] = 5
    reject('archive rejects inherited task5 outcomes', lambda: archive(spec)); plan['completed_attempts_reused'] = previous
    check('strict archive accepts exact restored protected fields', archive(spec)[0] is plan)
    runtime = worker.prepared(0); d = runtime['d']; saved_read = d.read; saved_sha = d.sha
    old_flock = runtime['fcntl']; output = namespace['JOB'] / 'worker'
    table[str(runtime['PREPARATION'])] = base; table[str(output.parent / 'job.json')] = job
    table[str(d.LAB / 'orchestration/state.json')] = {'active_lab_jobs': []}
    descriptor_paths = [str(d.LAB / 'orchestration/lease.lock'), *[str(d.LAB / 'orchestration/gpu-leases' / (uuid + '.lock')) for uuid in uuids]]
    class PassiveFDPath:
        def __init__(self, value): self.value = Path(value)
        def resolve(self): return self.value.resolve()
        def iterdir(self): return [Path('/proc/self/fd/' + str(index + 100)) for index in range(5)]
        def __str__(self): return str(self.value)
    runtime.update(Path=PassiveFDPath, os=SimpleNamespace(readlink=lambda path: descriptor_paths[int(path.name) - 100], pidfd_open=lambda *_: None),
        fcntl=SimpleNamespace(LOCK_SH=old_flock.LOCK_SH, LOCK_EX=old_flock.LOCK_EX, LOCK_NB=old_flock.LOCK_NB, flock=lambda *_: None))
    try:
        d.read = lambda path: table[str(path)]; d.sha = lambda path: hashes[str(path)]
        check('actual queue_admission accepts clean strict complete metadata and all five inherited locks', runtime['queue_admission'](output, GPU)[0] is plan)
        previous = job['command'][1]; job['command'][1] = str(Path(worker.prior.__file__).resolve())
        reject('queue_admission rejects old worker command before ownership', lambda: runtime['queue_admission'](output, GPU)); job['command'][1] = previous
        previous = plan['pending_attempt_indices']; plan['pending_attempt_indices'] = [0, 2, 3, 4, 5]
        reject('queue_admission protects complete pending suffix', lambda: runtime['queue_admission'](output, GPU)); plan['pending_attempt_indices'] = previous
    finally: d.read = saved_read; d.sha = saved_sha
    globals_ = reader.admission.__globals__; saved = {key: globals_[key] for key in ('read', 'sha', 'pinned')}
    try:
        globals_.update(read=lambda path: table[str(path)], sha=lambda path: hashes[str(path)],
            pinned=lambda link: table[link['path']] if hashes[link['path']] == link['sha256'] else (_ for _ in ()).throw(ValueError('Synthetic pin mismatch')))
        for mode, cpu in cpus.items():
            prep = HERE / (prefix + '-readout-' + mode + '-preparation-v2.json'); hashes[str(prep)] = digest(cpu); table[str(prep)] = cpu
            review = str(HERE / ('SYNTHETIC_TRAIN_' + mode + '_CPU_REVIEW_NO_ACTUAL.json')); hashes[review] = digest(review); table[review] = {'SYNTHETIC_REVIEW_ONLY': True}
            additions = dict(spec, root_source_admission={'path': review, 'sha256': hashes[review]})
            if mode in ('chunk', 'join'):
                audit = str(HERE / 'SYNTHETIC_TRAIN_OBSERVER_AUDIT_NO_ACTUAL.json'); hashes[audit] = digest(audit); table[audit] = {'SYNTHETIC_AUDIT_ONLY': True}
                additions.update(observer_audit={'path': audit, 'sha256': hashes[audit]}, attempt_index=0)
                if mode == 'chunk': additions.update(call_start=0, call_count=8)
                else:
                    chunks = str(HERE / 'SYNTHETIC_TRAIN_CURRENT_CHUNK_NO_ACTUAL.json'); hashes[chunks] = digest(chunks); table[chunks] = {'SYNTHETIC_CHUNK_ONLY': True}
                    additions['CURRENT_chunks'] = [{'path': chunks, 'sha256': hashes[chunks]}]
            sources = dict(cpu['source_sha256'], **{str(prep): hashes[str(prep)]})
            sources.update({value['path']: value['sha256'] for value in additions.values() if isinstance(value, dict)})
            if mode == 'join': sources.update({value['path']: value['sha256'] for value in additions['CURRENT_chunks']})
            hashes.update(sources)
            actual = dict(cpu, default_off=False, dispatch_admitted=True, source_sha256=sources, **additions)
            path = HERE / (prefix + '-readout-' + mode + '-admitted-plan-v3.json')
            reader.admission(actual, path, mode, 0); check('actual strict CPU ' + mode + ' admission accepts all exact declared bindings', True)
            previous = actual['GPU_manifest']; actual['GPU_manifest'] = None
            reject('CPU ' + mode + ' rejects null future GPU witness', lambda: reader.admission(actual, path, mode, 0)); actual['GPU_manifest'] = previous
            actual['invented_reward'] = 1
            reject('CPU ' + mode + ' rejects undeclared reward/outcome fields', lambda: reader.admission(actual, path, mode, 0)); actual.pop('invented_reward')
            reject('CPU ' + mode + ' rejects superseded actual route', lambda: reader.admission(actual, path.with_name(path.name.replace('-v3.json', '-v2.json')), mode, 0))
    finally: globals_.update(saved)
    check('new readout preserves original audit/CURRENT/join function codeobjects', reader.audit is reader.prior.audit
        and reader.export_chunk is reader.prior.export_chunk and reader.join_chunks is reader.prior.join_chunks)
    check('no framework or actual source evidence imported', not any(name in sys.modules for name in reader.FORBIDDEN))
    original = json.loads(proof1.read_text()); output = HERE / 'grpo31-base-remaining-independent-TRAIN-reader-resume-20261008-CPU-proof-v1.json'
    result = {'schema': 'grpo31_independent_TRAIN_strict_actual_metadata_CPU_source_proof_v1', 'status': 'PASS',
        'checks': CHECKS, 'check_count': len(CHECKS), 'proof_source': preparation.prior.link(__file__),
        'current_V2_sampler_RNG_source_pins': original['current_V2_sampler_RNG_source_pins'],
        'reused_103_original_execute_source_proof': preparation.prior.link(proof1),
        'actual_TRAIN_outcomes_read': False, 'GPU_HTTP_framework_service_Docker_rollout_calls': 0,
        'scope': 'Actual strict queue.validate/currentsource, queue_admission with passive inherited descriptors, full actual-shaped archive/CPU audit/chunk/join admission positive and negative metadata routes. Original actual observer/current tensor and payload checks remain pending earned real outcomes; no synthetic qualification.',
        'optimizer_admission': False, 'K6_admission': False, 'quality_admission': False,
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    with output.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'path': str(output), 'sha256': preparation.prior.sha(output), 'check_count': len(CHECKS), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
