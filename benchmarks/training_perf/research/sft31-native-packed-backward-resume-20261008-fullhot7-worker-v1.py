"""Held full-model hot7 lifetime screen over the unchanged selected native factory."""
from contextlib import contextmanager
import hashlib
import importlib.util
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
    ('    from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention',
     '    packed_layer_retention = hot7_context', 1),
    ('    plan = admission(args.plan)', '    plan = admission(args.plan)\n    require_hot_operation(plan)', 1),
    ("'scope': 'Lifetime-only selected native arithmetic; no quality reuse without identical final state'",
     "'scope': 'Lifetime-only native hot7 screen; exact hashes diagnostic; no automatic quality promotion'", 1),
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
    label = 'sft31_native_packed_backward_hot7_' + mode + '_resume_20261008_v1'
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


def require_hot_operation(plan):
    gate = plan['operation_gate']
    prior.require(set(gate) == {'path', 'sha256'} and prior.sha(gate['path']) == gate['sha256'],
                  'Actual earned hot-cache operation audit pin')
    value = prior.read(gate['path'])
    prior.require(value['status'] == 'HOT_NATIVE_CACHE_OPERATION_GATE_PASSED'
                  and value['next_all6_decision'] == 'HOT7_SCREEN_MERITED'
                  and value['semantic_gate']['all26_native_Y_prepared_witnesses_exact'] is True
                  and value['semantic_gate']['all_caps_cleanup_and_immutable_versions'] is True
                  and value['numerical_or_training_quality_qualified'] is False,
                  'Earned actual unchanged-native operation gate; no quality promotion')
    prior.require(plan['hot_cache'] == {'layers': list(range(53, 60)), 'first_layer': 0, 'last_layer': 59,
                  'held_byte_cap': 1960132608, 'extra_vs_current_layer_byte_cap': 1653571584,
                  'current_layer_byte_cap': 306561024}, 'Exact hot7 and unchanged native layer bounds')
    prior.require(plan['manifest_admission'] == {'template_default_off': True, 'actual_default_off': False,
                  'template_dispatch_allowed': True, 'actual_dispatch_allowed': True,
                  'other_non_source_fields_unchanged': True}, 'Declared single manifest admission flag transition')


@contextmanager
def hot7_context(native, norms, candidate):
    from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention
    if candidate:
        path = prior.HERE / 'sft31-native-packed-backward-resume-20261008-cache-v1.py'
        spec = importlib.util.spec_from_file_location('sft31_hot7_cache_frozen', path)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        context = helper.hot_layer_retention(native, norms, tuple(range(53, 60)), 1960132608, 0, 59)
    else:
        context = packed_layer_retention(native, norms, True)
    stats = None
    try:
        with context as (stats, clear):
            yield stats, clear
    finally:
        if stats is not None:
            stats['retention_enabled'] = True
            stats['configuration'] = 'hot7' if candidate else 'selected_one_layer'
            stats['maximum_native_current_layer_bytes'] = native._METRICS['GPU_peak_layer_bytes']


def prepared():
    prior.require(prior.sha(SOURCE) == SOURCE_SHA and prior.sha(LEASE_SOURCE) == LEASE_SHA,
                  'Original selected worker/ancestor ownership helper changed')
    prior.PREP = prior.HERE / 'sft31-native-packed-backward-resume-20261008-fullhot7-preparation-v1.json'
    prior.ADMITTED = prior.HERE / 'sft31-native-packed-backward-resume-20261008-fullhot7-admitted-plan-v1.json'
    prior.__file__ = str(Path(__file__).resolve())
    prior.queued_leases = queued_leases
    prior.hot7_context = hot7_context
    prior.require_hot_operation = require_hot_operation
    prior.ORIGINAL_WORKER_SHA = SOURCE_SHA
    prior.LEASE_HELPER_SHA = LEASE_SHA
    prior.main = routed(ORIGINAL_MAIN, MAIN_ROUTES, vars(prior))[0]
    return prior


if __name__ == '__main__':
    prepared().main()
