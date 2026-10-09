"""Selected source/ownership body with an evidence-based whole-job600s ceiling."""
import hashlib
import inspect
import os
from pathlib import Path
import sys

import e2b_sft_critical_path_profile_lease_resume_20261008 as lease
import sft31_packed_gpu_retention_sft_resume_20261008 as prior

sys.path.insert(0, str(prior.HERE.parent))

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = 'c1d10f3f5325701669bcd27f6bd905f6baf6e45791cf28f3644b6d46113d99b1'
LEASE_SOURCE = Path(lease.__file__).resolve()
LEASE_SHA = '1d18616172cba2772bb4565b062c2d299b045ccaada5ea272f108663ca4f617b'
ORIGINAL_MAIN = prior.main
ORIGINAL_QUEUED = lease.queued_ancestor_leases
QUEUED_ROUTES = (
    ("job['kind']=='diagnostic' and job['diagnostic_timing'] is True",
     "job['kind']=='performance' and job['diagnostic_timing'] is False", 1),
    ("    command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(Path(entry_path).resolve()),\n        '--run','--plan',str(Path(plan_path).resolve()),'--output','{output}']",
     "    command=plan['queue_templates'][plan['lease_provenance']['job_label']]['command']", 1),
    ("len(launch['cores'])==26", "len(launch['cores'])==plan['resources']['cpu_threads']", 1),
)
MAIN_ROUTES = (
    ("Bounded330s SFT worker", "Bounded600s SFT worker", 1),
    ('    from e2b_actor_density_v1 import inherited_leases\n    leases = inherited_leases(tuple(range(6)))',
     "    leases = queued_leases(args.output, plan, args.plan, __file__, args.mode)\n    args.output.mkdir(parents=True, exist_ok=True)\n    write(args.output / ('lease-startup-rank' + os.environ['RANK'] + '.json'), {\n        'rank': int(os.environ['RANK']), 'mode': args.mode, 'rank_PID': os.getpid(),\n        'entry_sha256': sha(__file__), 'original_worker_sha256': ORIGINAL_WORKER_SHA,\n        'lease_helper_sha256': LEASE_HELPER_SHA, 'plan_sha256': sha(args.plan),\n        'framework_imports': 0, 'GPU_calls': 0, 'queue_ancestor_lease_witness': leases})", 1),
    ("'lease_FDs': leases, 'source_sha256': plan['source_sha256'],",
     "'queue_ancestor_lease_witness': leases, 'source_sha256': plan['source_sha256'],", 1),
)


def routed(function, routes, namespace):
    original = inspect.getsource(function)
    changed = original
    for before, after, count in routes:
        prior.require(changed.count(before) == count and after not in changed, 'Exact declared startup route')
        changed = changed.replace(before, after)
    inverse = changed
    for before, after, count in reversed(routes):
        prior.require(inverse.count(after) == count, 'Exact inverse startup route')
        inverse = inverse.replace(after, before)
    prior.require(inverse == original, 'Only declared ownership/metadata seams')
    exec(compile(changed, __file__ + ':' + function.__name__, 'exec'), namespace)
    return namespace[function.__name__], hashlib.sha256(changed.encode()).hexdigest()


def queued_leases(output, plan, plan_path, entry_path, mode):
    prior.require(mode in ('control', 'retain') and Path(plan_path).resolve() == prior.ADMITTED,
                  'Exact current arm/plan for ancestor witness')
    label = 'sft31_packed_gpu_retention_' + mode + '_resume_20261008_v6'
    template = plan['queue_templates'][label]
    resources = {key: template[key] for key in ('cpu_threads', 'worker_threads', 'max_ram_gib',
                                               'timeout_seconds', 'max_gpu_memory_mib')}
    budget = plan['budget']
    prior.require(resources == {'cpu_threads': budget['CPU_threads'], 'worker_threads': budget['worker_threads'],
                  'max_ram_gib': budget['host_RAM_GiB'], 'timeout_seconds': budget['queue_seconds'],
                  'max_gpu_memory_mib': budget['GPU_memory_MiB']}, 'Exact protected large SFT resource projection')
    command = [str(prior.ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
               str(Path(entry_path).resolve()), '--run', '--plan', str(Path(plan_path).resolve()),
               '--mode', mode, '--output', '{output}']
    prior.require(template['command'] == command and template['label'] == label,
                  'Exact protected current worker/plan/mode command')
    prior.require(all(plan['source_sha256'].get(path) == digest for path, digest in plan['fixture_sha256'].items()),
                  'Original fixture pins also belong to exact queued source closure')
    view = {**plan, 'uuids': plan['GPU_UUIDs'], 'resources': resources,
            'lease_provenance': {'job_label': label, 'preparation_path': str(prior.PREP)}}
    namespace = dict(vars(lease))
    verify, source_sha = routed(ORIGINAL_QUEUED, QUEUED_ROUTES, namespace)
    result = verify(output, view, plan_path, entry_path)
    return {**result, 'queued_wrapper_source_sha256': source_sha,
            'ownership_scope': 'Seven OFD FLOCKs on exact direct torchrun ancestor; no rank-local inherited FD claim',
            'resource_projection': resources}


def prepared():
    prior.require(prior.sha(SOURCE) == SOURCE_SHA and prior.sha(LEASE_SOURCE) == LEASE_SHA,
                  'Original selected worker/ancestor ownership helper changed')
    prior.PREP = prior.HERE / 'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-preparation-v1.json'
    prior.ADMITTED = prior.HERE / 'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-admitted-plan-v1.json'
    prior.__file__ = str(Path(__file__).resolve())
    prior.queued_leases = queued_leases
    prior.ORIGINAL_WORKER_SHA = SOURCE_SHA
    prior.LEASE_HELPER_SHA = LEASE_SHA
    prior.main = routed(ORIGINAL_MAIN, MAIN_ROUTES, vars(prior))[0]
    return prior


if __name__ == '__main__':
    prepared().main()
