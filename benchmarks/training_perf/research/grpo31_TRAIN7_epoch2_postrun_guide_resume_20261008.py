"""Held epoch2 v5 CPU routes from fixed admission metadata; no dispatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo31-TRAIN7-independent-epoch2-resume-20261008'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch2_resume_20261008_v3'
AUDIT_LABEL = 'grpo31_TRAIN7_fastapi13786_epoch2_CPU_audit_resume_20261008_v1'
PINS = {
    'admitted-plan-v4.json': 'f9c075d25aa133f2379e6f3a5103a816bff3f7d7173d436e01a44644983b69a6',
    'manifest-v3.json': '103249f96f631da5f0b624ec7d3dbe07999976db6d2fee56748a015e25869bdd',
    'root-source-admission-v2.json': '79590a2f1cefd0c1849dd21cbfd0e04b426d970bfac867c0a6e3081ecf1711b8',
    'readout-audit-preparation-v5.json': '0796c18ebf86e8d89e3cdb7b8334ff2d076cd8dd447cc911936f115050cb5f60',
    'readout-chunk-preparation-v5.json': '057a21241803c1af5c8b6d72538ccfe6030e7856c39d1045ef0cfc4a3ac02900',
    'readout-join-preparation-v5.json': 'd10905634c4a0a6e1d383cdac0ad6cb7579c4695054cb299fd9fc9446fcb85a7',
}
READ_BYTES = 0


def require(value, message):
    if not value:
        raise ValueError(message)


def small_bytes(path):
    global READ_BYTES
    path = Path(path)
    require(path.stat().st_size <= 2**20, 'Only fixed small source/metadata files')
    data = path.read_bytes()
    READ_BYTES += len(data)
    require(READ_BYTES <= 8 * 2**20, 'Eight MiB source/metadata read budget')
    return data


def link(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(small_bytes(path)).hexdigest()}


def read(path):
    return json.loads(small_bytes(path))


def output(suffix):
    return HERE / (PREFIX + '-' + suffix)


def write(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(data)
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def frozen():
    links = {name: link(output(name)) for name in PINS}
    require(all(links[name]['sha256'] == digest for name, digest in PINS.items()), 'Exact actual epoch2 v3 admission and v5 CPU routes')
    return links


def bindings(links):
    return {key: links[name] for key, name in [('GPU_manifest', 'manifest-v3.json'),
        ('GPU_admitted_plan', 'admitted-plan-v4.json'), ('root_source_admission', 'root-source-admission-v2.json')]}


def held_plan(mode, bound, audit=None, row=None, start=None):
    path = output('readout-' + mode + '-preparation-v5.json')
    plan = read(path)
    require(plan['default_off'] is True and plan['dispatch_admitted'] is False
        and plan['original_density_limits'] == {'mean_abs': .02, 'max_abs': .10}
        and plan['resources']['max_RAM_bytes'] == 2 * 2**30
        and plan['resources']['worker_seconds'] == 110 and plan['resources']['external_seconds'] == 120,
        'Original density scope and CPU caps unchanged')
    plan.update(bound)
    evidence = dict(bound)
    if mode == 'chunk':
        require(audit is not None and row is not None and type(start) is int and start % 8 == 0
            and 0 <= start < row['calls'], 'Only actual strict-audited original ranges')
        plan.update(observer_audit=audit, attempt_index=row['attempt_index'], call_start=start,
            call_count=min(8, row['calls'] - start))
        evidence['observer_audit'] = audit
    plan['source_sha256'] = {**plan['source_sha256'], str(path): link(path)['sha256'],
        **{value['path']: value['sha256'] for value in evidence.values()}}
    return plan


def manifest(mode, plan, stem, label):
    return dict(label=label, kind='cpu', gpus=[], cpu_threads=1, worker_threads=1,
        max_ram_gib=2, timeout_seconds=120, environment={}, default_off=True,
        dispatch_allowed=False, root_authorized_once=False,
        command=['/usr/bin/python3', plan['reader']['path'], '--run', '--mode', mode,
            '--epoch', '2', '--plan', str(HERE / (stem + '-admitted-plan-v6.json')),
            '--output', str(HERE / (stem + '-result-v1.json'))], source_sha256=dict(plan['source_sha256']),
        decision='Unchanged original selected-action CURRENT/shared-BASE CPU ' + mode
            + '; .02 mean/.10 max density gates, no full-policy, SUMMARY, optimizer, K6 or quality admission.')


def bind_current():
    links = frozen()
    bound = bindings(links)
    audit_path = output('readout-audit-result-v1.json')
    require(audit_path.exists(), 'Strict epoch2 CPU audit actual C0 required; pending audit hash remains null')
    cpu_plan_path = output('readout-audit-admitted-plan-v6.json')
    cpu_plan = read(cpu_plan_path)
    held = held_plan('audit', bound)
    require(cpu_plan == dict(held, default_off=False, dispatch_admitted=True), 'Exact original CPU APv6 authority')
    queue = JOB.parent / AUDIT_LABEL
    receipt, launch, job = (read(queue / name) for name in ('receipt.json', 'launch.json', 'job.json'))
    route = manifest('audit', held, PREFIX + '-readout-audit', AUDIT_LABEL)['command']
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and receipt.get('resource_violation') is None and receipt['command'] == launch['command'] == route
        and receipt['gpus'] == launch['gpus'] == job['gpus'] == [] and job['kind'] == 'cpu'
        and job['cpu_threads'] == job['worker_threads'] == 1 and job['max_ram_gib'] == 2
        and job['timeout_seconds'] == 120 and job['default_off'] is False and job['dispatch_allowed'] is True
        and launch['job_sha256'] == link(queue / 'job.json')['sha256']
        and launch['source_sha256'] == job['source_sha256'] == dict(held['source_sha256'], **{str(cpu_plan_path): link(cpu_plan_path)['sha256']}),
        'Actual exact CPU C0 and source closure; scheduling root_authorized_once is not CPU mathematical authority')
    audit = read(audit_path)
    require(audit['schema'] == 'grpo31_TRAIN_complete_epoch_CPU_audit_v1'
        and audit['status'] == 'ACTUAL_CLOSED_ORIGINAL_TRAIN_EPOCH_AUDITED'
        and all(audit[key] == value for key, value in bound.items()) and audit['CPU_plan'] == link(cpu_plan_path)
        and audit['planned_group_denominator'] == 6 and audit['optimizer_admission'] is False
        and audit['quality_admission'] is False
        and audit['binding']['policy'] == {'version': 'base', 'alias': 'gemma-4-31b-it-qat-w4a16-ct',
            'checkpoint': 'kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'}
        and audit['CPU_resources']['GPU_HTTP_framework_calls'] == 0
        and audit['CPU_resources']['wall_seconds'] <= 110 and audit['CPU_resources']['peak_RSS_bytes'] <= 2 * 2**30,
        'Only original actual strict CPU audit')
    rows = audit['episodes']
    require(rows and [r['attempt_index'] for r in rows] == list(range(2, 2 + len(rows)))
        and all(r['seed'] == 2026092900 + r['attempt_index'] and 0 < r['calls'] <= 60
            and 0 < r['actions'] <= 60 * 2048
            and r['required_call_chunks'] == list(range((r['calls'] + 7) // 8)) for r in rows),
        'Only actual earned contiguous original pending suffix, no new seed selection')
    packets = []
    for row in rows:
        for start in range(0, row['calls'], 8):
            stem = PREFIX + '-readout-chunk-attempt' + str(row['attempt_index']) + '-calls' + str(start)
            label = 'grpo31_TRAIN7_fastapi13786_epoch2_CPU_CURRENT_attempt' + str(row['attempt_index']) + '_calls' + str(start) + '_resume_20261008_v1'
            plan = held_plan('chunk', bound, link(audit_path), row, start)
            packets.append({'held_binding': write(HERE / (stem + '-root-binding-preparation-v1.json'), plan),
                'held_manifest': write(HERE / (stem + '-manifest-preparation-v1.json'), manifest('chunk', plan, stem, label))})
    return {'dispatch_admitted': False, 'packets': packets}


def prepare():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [45], 'CPU45 source preparation only')
    links = frozen()
    bound = bindings(links)
    plan = held_plan('audit', bound)
    audit_binding = write(output('postrun-readout-audit-root-binding-preparation-v1.json'), plan)
    mf = write(output('postrun-readout-audit-manifest-preparation-v1.json'),
        manifest('audit', plan, PREFIX + '-readout-audit', AUDIT_LABEL))
    guide = dict(schema='grpo31_TRAIN7_epoch2_v5_postrun_CPU_guide_v1', default_off=True,
        dispatch_admitted=False, generator=link(Path(__file__)), exact_bindings=links,
        audit_binding=audit_binding, audit_manifest=mf,
        GPU_receipt={'path': str(JOB / 'receipt.json'), 'sha256': None},
        phase_result={'path': str(JOB / 'worker/result.json'), 'sha256': None},
        observer_audit={'path': str(output('readout-audit-result-v1.json')), 'sha256': None},
        frozen_sources_verified='Only the small pinned files listed here; inherited large source digests copied unchanged and not rehashed.',
        CPU_resources={'queue_CPU': 1, 'math_threads': 1, 'queue_RAM_GiB': 2,
            'original_AS_RSS_ceiling_bytes': 2 * 2**30, 'worker_seconds': 110, 'queue_seconds': 120},
        root_admission={'actual_audit_AP': str(output('readout-audit-admitted-plan-v6.json')),
            'only_CPU_AP_flag_changes': {'default_off': False, 'dispatch_admitted': True},
            'CPU_manifest_changes': {'default_off': False, 'dispatch_allowed': True},
            'CPU_manifest_root_authorized_once': 'May remain false: actual CPU AP flags and exact original admission provide authority; do not invent an additional scheduling gate.',
            'add_actual_CPU_AP_path_SHA_to_manifest_sources': True,
            'extra_CPU_AP_source_entries_not_allowed': True,
            'audit_root_source_admission_is_exact_GPU_review': bound['root_source_admission']},
        required_order=['Actual GPU v3 C0, not timed out/resource violation, original complete phase and verified owned drains; then independently verify original GPU archive/source/lease route.',
            'Admit exact original v5 audit APv6 and CPU manifest; source closure equality and original owner/lifetime/affinity/numeric gates execute in unchanged reader.',
            'Only after strict CPU audit C0 run this helper --bind-current under CPU source budget; derive contiguous attempt indices/call counts from actual audit, never assume 60 calls or duplicate seeds0/1.',
            'Root admit exact per-attempt call-start APv6; close every original eight-call chunk C0 before join.',
            'Prepare each original v5 join from actual audit and all ordered C0 chunk result links. Copy exact held join fields; append only GPU links/root GPU review, observer_audit, attempt_index, CURRENT_chunks; exact source union is held sources + held file + these links + chunk links.',
            'Hash closed immutable chunk outputs by streaming once for the original join source binding. Use retained CPU receipts; do not scan live payloads.',
            'Close original join C0 and original typed earned prefix before any next epoch. Preserve original remaining seeds/lifetimes/objective; never replay a completed episode.'],
        join_paths={'AP': PREFIX + '-readout-join-attempt{actual_attempt_index}-admitted-plan-v6.json',
            'result': PREFIX + '-readout-join-attempt{actual_attempt_index}-result-v1.json'},
        scope='Original selected-action native head using common-checkpoint immutable BASE shared backbone; independent full-policy forward and SUMMARY density unqualified.',
        density_limits={'mean_abs': .02, 'max_abs': .10}, planned_denominator=6,
        postrun_cost='Audit loads retained full phase/bounded-result floats and numeric evidence. Reserve the existing 2GiB ceiling. Each earned attempt has at most eight 120s chunks plus one 120s join; actual costs are not predicted from active utilization.',
        admissions={'optimizer': False, 'K6': False, 'full_cycle': False, 'quality': False, 'performance': False},
        CPU_source_preparation={'affinity': [45], 'math_threads': 1,
            'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0], 'wall_seconds': time.monotonic()-began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'read_bytes': READ_BYTES, 'max_read_bytes': 8*2**20, 'GPU_HTTP_container_framework_calls': 0})
    return write(output('postrun-v5-CPU-latebinding-guide-v1.json'), guide)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--bind-current', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare() if args.prepare else bind_current() if args.bind_current else {'status': 'DEFAULT_OFF'}))
