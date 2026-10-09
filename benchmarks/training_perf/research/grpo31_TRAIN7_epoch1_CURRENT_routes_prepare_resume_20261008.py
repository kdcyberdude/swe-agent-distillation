"""Held original CURRENT routes; bind only after actual strict CPU CLOSED0."""
import argparse
import hashlib
import json
import os
import re
import resource
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
PREFIX = 'grpo31-TRAIN7-independent-epoch1-resume-20261008'
GUIDE = HERE / (PREFIX + '-CURRENT-routes-latebinding-preparation-v1.json')
AUDIT = HERE / (PREFIX + '-readout-audit-result-v1.json')
AUDIT_PLAN = HERE / (PREFIX + '-readout-audit-admitted-plan-v5.json')
PINS = {
    'postrun-closure-preparation-v1.json': '10eb304aee7714a7495dedb6ced95883cb61e59bf4886666a2d49989f7cb9908',
    'admitted-plan-v3.json': 'cfa092a25dfdbabcb64bf703d139e01219f2eff294f668d58b525891a380ee59',
    'manifest-v2.json': 'e6a6a6a8ff28be9118821c83160a0f41df5fef9fcae48669d4a513c92d4b195c',
    'root-source-admission-v1.json': '298d8b1f5a246083c00218abbb5011e7d7e760a5e40fd6d0a56705e24905ed95',
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def frozen_links():
    values = {suffix: link(HERE / (PREFIX + '-' + suffix)) for suffix in PINS}
    require(all(values[key]['sha256'] == digest for key, digest in PINS.items()),
        'Exact frozen original epoch1 binding required')
    return values


def root_bindings(links):
    return {key: links[suffix] for key, suffix in [
        ('GPU_manifest', 'manifest-v2.json'), ('GPU_admitted_plan', 'admitted-plan-v3.json'),
        ('root_source_admission', 'root-source-admission-v1.json')]}


def make_plan(mode, bindings, audit_link, chunks=None, start=None):
    held = HERE / (PREFIX + '-readout-' + mode + '-preparation-v4.json')
    plan = read(held)
    require(plan['default_off'] is True and plan['dispatch_admitted'] is False
        and plan['original_density_limits'] == {'mean_abs': .02, 'max_abs': .10}
        and plan['resources']['max_RAM_bytes'] == 2 * 2**30
        and plan['resources']['worker_seconds'] == 110
        and plan['resources']['external_seconds'] == 120, 'Original arithmetic/scope/caps unchanged')
    plan.update(bindings, observer_audit=audit_link, attempt_index=1)
    if mode == 'chunk':
        require(type(start) is int and start in range(0, 60, 8), 'Only an earned original call range')
        plan.update(call_start=start, call_count=min(8, 60 - start))
    else:
        require(mode == 'join' and chunks is not None and len(chunks) == 8, 'All eight original CURRENT ranges')
        plan['CURRENT_chunks'] = chunks
    plan['source_sha256'] = {**plan['source_sha256'], str(held): sha(held),
        **{item['path']: item['sha256'] for item in bindings.values()},
        audit_link['path']: audit_link['sha256'],
        **({item['path']: item['sha256'] for item in chunks} if chunks else {})}
    return plan


def names(mode, start=None):
    suffix = '-readout-chunk-attempt1-calls' + str(start) if mode == 'chunk' else '-readout-join-attempt1'
    stem = PREFIX + suffix
    label_suffix = 'attempt1_calls' + str(start) if mode == 'chunk' else 'join_attempt1'
    return stem, 'grpo31_TRAIN7_fastapi13786_epoch1_CPU_CURRENT_' + label_suffix + '_resume_20261008_v1'


def manifest(mode, plan, start=None):
    stem, label = names(mode, start)
    return dict(label=label, kind='cpu', gpus=[], cpu_threads=1, worker_threads=1,
        max_ram_gib=2, timeout_seconds=120, environment={},
        command=['/usr/bin/python3', plan['reader']['path'], '--run', '--mode', mode,
            '--epoch', '1', '--plan', str(HERE / (stem + '-admitted-plan-v5.json')),
            '--output', str(HERE / (stem + '-result-v1.json'))],
        source_sha256=dict(plan['source_sha256']), default_off=True, dispatch_allowed=False,
        root_authorized_once=False,
        decision='Original bounded common-BASE selected-action CURRENT ' + mode
            + '; unchanged native head/shared backbone and original .02 mean/.10 max density gates. '
            + 'No rollout, independent whole-policy forward, SUMMARY density, learner, K6 or quality qualification.')


def closed_job(label, command, plan_path, max_ram=None):
    job_root = QUEUE / label
    require((job_root / 'receipt.json').exists(), 'Actual strict CPU CLOSED0 receipt required before binding')
    receipt, launch, job = (read(job_root / name) for name in ('receipt.json', 'launch.json', 'job.json'))
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and receipt['command'] == launch['command'] == command
        and receipt['gpus'] == launch['gpus'] == job['gpus'] == []
        and job['kind'] == 'cpu' and job['cpu_threads'] == job['worker_threads'] == 1
        and job['timeout_seconds'] == 120 and job['environment'] == {}
        and job['default_off'] is False and job['dispatch_allowed'] is True and job['root_authorized_once'] is True
        and (max_ram is None or job['max_ram_gib'] == max_ram)
        and launch['source_sha256'] == job['source_sha256']
        and launch['job_sha256'] == sha(job_root / 'job.json')
        and job['source_sha256'].get(str(plan_path)) == sha(plan_path),
        'Exact root-admitted CPU route and retained lease receipt required')
    return {'receipt': link(job_root / 'receipt.json'), 'launch': link(job_root / 'launch.json'),
        'job': link(job_root / 'job.json')}


def audit_gate():
    require(AUDIT.exists(), 'Actual strict epoch1 audit CLOSED0 required first; prospective hashes remain null')
    links = frozen_links()
    bindings = root_bindings(links)
    audit = read(AUDIT)
    audit_command = ['/usr/bin/python3', str(HERE / 'grpo31_TRAIN7_readout_v4_resume_20261008.py'),
        '--run', '--mode', 'audit', '--epoch', '1', '--plan', str(AUDIT_PLAN), '--output', str(AUDIT)]
    closed = closed_job('grpo31_TRAIN7_fastapi13786_epoch1_CPU_audit_resume_20261008_v1', audit_command, AUDIT_PLAN)
    require(audit['schema'] == 'grpo31_TRAIN_complete_epoch_CPU_audit_v1'
        and audit['status'] == 'ACTUAL_CLOSED_ORIGINAL_TRAIN_EPOCH_AUDITED'
        and all(audit[key] == value for key, value in bindings.items())
        and audit['CPU_plan'] == link(AUDIT_PLAN)
        and audit['planned_group_denominator'] == 6
        and audit['optimizer_admission'] is False and audit['quality_admission'] is False
        and audit['binding']['policy'] == {'version': 'base', 'alias': 'gemma-4-31b-it-qat-w4a16-ct',
            'checkpoint': 'kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'}
        and audit['CPU_resources']['wall_seconds'] <= 110
        and audit['CPU_resources']['peak_RSS_bytes'] <= 2 * 2**30
        and audit['CPU_resources']['GPU_HTTP_framework_calls'] == 0,
        'Only original common-checkpoint BASE scope and completed strict CPU audit')
    rows = audit['episodes']
    require(len(rows) == 1 and rows[0]['attempt_index'] == 1 and rows[0]['seed'] == 2026092901
        and rows[0]['calls'] == 60 and rows[0]['actions'] == 45562
        and rows[0]['required_call_chunks'] == list(range(8)), 'All and only actual earned attempt1 calls')
    return bindings, link(AUDIT), closed


def bind(mode):
    guide = read(GUIDE)
    require(guide['generator'] == link(Path(__file__).resolve()), 'Frozen source-prepared generator')
    bindings, audit_link, audit_closed = audit_gate()
    if mode == 'chunk':
        packets = []
        for start in range(0, 60, 8):
            plan = make_plan('chunk', bindings, audit_link, start=start)
            stem, _ = names('chunk', start)
            packets.append({'binding_preparation': write(HERE / (stem + '-root-binding-preparation-v1.json'), plan),
                'manifest_preparation': write(HERE / (stem + '-manifest-preparation-v1.json'), manifest('chunk', plan, start))})
    else:
        chunks = []
        closed_chunks = []
        for start in range(0, 60, 8):
            stem, label = names('chunk', start)
            actual_plan = HERE / (stem + '-admitted-plan-v5.json')
            output = HERE / (stem + '-result-v1.json')
            held = make_plan('chunk', bindings, audit_link, start=start)
            actual = read(actual_plan)
            require(actual == dict(held, default_off=False, dispatch_admitted=True), 'Exact original root chunk authority')
            mf = manifest('chunk', held, start)
            closed_chunks.append(closed_job(label, mf['command'], actual_plan, max_ram=2))
            with output.open('rb') as stream:
                stream.seek(-2048, os.SEEK_END)
                tail = stream.read().decode()
            matched = re.search(r'  "CPU_plan": (\{.*?\})\s*,\s*\n  "CPU_resources":', tail, re.S)
            require(matched is not None and json.loads(matched.group(1)) == link(actual_plan), 'Exact original chunk result route')
            chunks.append(link(output))
        plan = make_plan('join', bindings, audit_link, chunks=chunks)
        stem, _ = names('join')
        packets = [{'binding_preparation': write(HERE / (stem + '-root-binding-preparation-v1.json'), plan),
            'manifest_preparation': write(HERE / (stem + '-manifest-preparation-v1.json'), manifest('join', plan)),
            'actual_CLOSED0_chunks': closed_chunks}]
    return {'dispatch_admitted': False, 'actual_audit_CLOSED0': audit_closed, 'packets': packets}


def prepare():
    began = time.monotonic()
    require(list(os.sched_getaffinity(0)) == [45], 'Root allocated small source-preparation CPU45 only')
    links = frozen_links()
    controls = []
    for start in (0, 8, 16):
        job_root = QUEUE / ('grpo31_TRAIN7_fastapi13786_epoch0_CPU_CURRENT_attempt0_calls' + str(start) + '_resume_20261008_v1')
        receipt = read(job_root / 'receipt.json')
        require(receipt['exit_code'] == 0, 'Original bounded CPU cost witness required')
        controls.append({'receipt': link(job_root / 'receipt.json'), 'wall_seconds': receipt['wall_seconds']})
    value = dict(schema='grpo31_TRAIN7_epoch1_CURRENT_routes_latebinding_preparation_v1',
        default_off=True, dispatch_admitted=False, generator=link(Path(__file__).resolve()),
        bindings=links,
        chunk_preparation=link(HERE / (PREFIX + '-readout-chunk-preparation-v4.json')),
        join_preparation=link(HERE / (PREFIX + '-readout-join-preparation-v4.json')),
        observer_audit={'path': str(AUDIT), 'sha256': None},
        chunks=[{'attempt_index': 1, 'call_start': start, 'call_count': min(8, 60 - start),
            'actual_plan_path': str(HERE / (names('chunk', start)[0] + '-admitted-plan-v5.json')),
            'actual_output_path': str(HERE / (names('chunk', start)[0] + '-result-v1.json'))}
            for start in range(0, 60, 8)],
        original_source_scope='Original selected-action native head using the common-checkpoint BASE shared backbone; independent whole-policy forward and SUMMARY density remain unqualified.',
        density_limits={'mean_abs': .02, 'max_abs': .10}, original_denominator=6,
        original_earned_attempt_only=1, no_new_seed_selection=True,
        CPU_resources={'CPU_threads': 1, 'math_threads': 1, 'queue_RAM_gib': 2,
            'original_AS_and_RSS_ceiling_bytes': 2 * 2**30, 'worker_seconds': 110, 'queue_seconds': 120},
        root_mutations_required={'plan_flags': {'default_off': False, 'dispatch_admitted': True},
            'manifest_flags': {'default_off': False, 'dispatch_allowed': True, 'root_authorized_once': True},
            'add_actual_plan_path_and_SHA_to_manifest_sources': True,
            'all_other_plan_fields_and_exact_original_source_closure_preserved': True},
        latebinding_order=['strict original epoch1 audit actual CLOSED0', '--bind-chunks',
            'root admit and close all eight chunks', '--bind-join', 'root admit and close original join',
            'prepare and root admit typed prefix2', 'only then prepare original epoch2'],
        original_control_costs=controls,
        cost_rationale={'old_largest_chunk_queue_seconds': max(row['wall_seconds'] for row in controls),
            'old_largest_chunk_peak_RSS_bytes': 439087104,
            'old_phase_bytes': 7491694, 'new_phase_bytes': 21294925,
            'old_handoff_bytes': 6012822, 'new_handoff_bytes': 17173422,
            'reason_for_original_full_2GiB_reservation': 'Epoch1 retained inputs are about 2.86 times larger; naive old peak scaling reaches about 1.25GB. Reserve the existing 2GiB cap rather than repeat the old .65GiB allocation.',
            'eight_chunks_plus_join_max_queue_seconds': 1080,
            'later_chunk_output_hashing_required_once_for_root_source_binding': True,
            'payload_or_dense_source_hashing_during_SFT_pair': False},
        optimizer_admission=False, K6_admission=False, quality_admission=False,
        source_preparation_resources={'affinity': sorted(os.sched_getaffinity(0)),
            'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'GPU_HTTP_Docker_framework_calls': 0})
    return write(GUIDE, value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--bind-chunks', action='store_true')
    parser.add_argument('--bind-join', action='store_true')
    args = parser.parse_args()
    require(sum((args.prepare, args.bind_chunks, args.bind_join)) <= 1, 'One held source-preparation stage at a time')
    print(json.dumps(prepare()) if args.prepare else json.dumps(bind('chunk')) if args.bind_chunks
        else json.dumps(bind('join')) if args.bind_join else 'DEFAULT_OFF')
