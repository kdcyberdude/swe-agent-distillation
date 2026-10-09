"""Held matched hot7 original/mapped CPU-layout screen over the unchanged selected native factory."""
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
ORIGINAL_INSTRUMENT = prior.instrument_source
_ACTIVE_QUALITY_CONTEXT = None
_INITIAL_REFERENCE_RECEIPT = {}
QUALITY_SCORE = '''        records = score_local(policy, quality_fixture, hidden=hidden, head=head, config=config,
            device=device, native_context=common_native_attention, rank=rank, world_size=world,
            optimizer=optimizer, accelerator_rng_context=lambda: torch.random.fork_rng(devices=[rank]))'''

def instrument_source(source):
    changed = ORIGINAL_INSTRUMENT(source)
    prior.require(changed.count(QUALITY_SCORE) == 1, 'Exact original common-native NLL call seam')
    wrapped = ('        with _quality_native_cache_context():\n'
        '            if label == "initial":\n'
        '                records = _quality_initial_reference_records(rank, adapter_digest(), policy, optimizer, quality_fixture)\n'
        '            else:\n' + '\n'.join('        '+line for line in QUALITY_SCORE.splitlines()))
    changed = changed.replace(QUALITY_SCORE, wrapped)
    prior.require(changed.replace(wrapped, QUALITY_SCORE) == ORIGINAL_INSTRUMENT(source), 'Only original no-grad NLL cache scope seam')
    return changed

def quality_native_cache_context():
    prior.require(_ACTIVE_QUALITY_CONTEXT is not None, 'Active training lifetime required for quality boundary')
    return _ACTIVE_QUALITY_CONTEXT()


def quality_initial_reference_records(rank, actual_adapter_digest, policy, optimizer, fixture):
    import random
    import torch
    import transformers
    from research.sft_quality_nll_v1 import state_digest
    plan = prior.read(prior.ADMITTED)
    gate = plan['initial_NLL_reference']
    for pin in gate['actual_reference_metadata'].values():
        prior.require(prior.sha(pin['path']) == pin['sha256'], 'Sealed original initial NLL reference changed')
    reference = prior.read(gate['actual_reference_metadata']['result']['path'])
    quality = prior.read(gate['actual_reference_metadata']['quality']['path'])
    prior.require(str(torch.__version__) == reference['torch'] and transformers.__version__ == reference['transformers']
        and actual_adapter_digest == reference['per_rank'][rank]['initial_adapter_sha256'] == gate['initial_adapter_SHA256_per_rank'][rank]
        and not optimizer.state and all(p.grad is None for group in optimizer.param_groups for p in group['params']),
        'Actual represented initial adapters/original empty Adam and gradients/library contract for NLL reuse')
    prior.require(not torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
        and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, 'Original actual evaluation math flags for initial NLL reuse')
    prior.require(fixture == prior.read(plan['original_quality_policy']['fixture'])
        and quality['initial']['inputs_sha256'] == plan['original_quality_policy']['fixture_sha256'], 'Exact represented evaluation tokens/masks')
    before = state_digest(policy, optimizer)
    cpu_rng, gpu_rng, python_rng = torch.get_rng_state(), torch.cuda.get_rng_state(rank), random.getstate()
    item = quality['initial']['per_rank'][rank]
    prior.require(item['rank'] == rank and len(item['records']) == 8
        and all(record['rank'] == rank and record['evaluation_index'] % 6 == rank for record in item['records']),
        'Original collective-compatible real/padding record assignment')
    records = [dict(record) for record in item['records']]
    prior.require(state_digest(policy, optimizer) == before and torch.equal(cpu_rng, torch.get_rng_state())
        and torch.equal(gpu_rng, torch.cuda.get_rng_state(rank)) and python_rng == random.getstate(),
        'Initial score reference reads preserve original actual model/Adam/gradients/RNG state')
    _INITIAL_REFERENCE_RECEIPT.update(reference_quality=gate['actual_reference_metadata']['quality'],
        actual_initial_adapter_SHA256=actual_adapter_digest, original_empty_Adam_and_gradients=True,
        state_and_RNG_unchanged=True, physical_records=8, original_initial_NLL_forward_calls_this_job=0,
        represented_initial_state_and_evaluation_source_contract=gate['source_identity_proof'])
    return records

ORIGINAL_QUEUED = lease.queued_ancestor_leases
ORIGINAL_ADMISSION = prior.admission
ADMISSION_ROUTES = (
    ("('default_off', 'dispatch_allowed', 'source_sha256')", "('default_off', 'dispatch_allowed', 'source_sha256', 'layout_validation_gate')", 1),
    ("                                    review['path']: review['sha256']}", "                                    review['path']: review['sha256'], **layout_validation_closure(plan)}", 1),
)
_layout_spec = importlib.util.spec_from_file_location('mapped_native_CPU_layout_storage', SOURCE.parent/'sft31-native-packed-backward-resume-20261008-host-layout-cache-v1.py')
layout = importlib.util.module_from_spec(_layout_spec); _layout_spec.loader.exec_module(layout)
_shared_spec = importlib.util.spec_from_file_location('shared_native_CPU_layout_validation', SOURCE.parent/'sft31-native-packed-backward-resume-20261008-host-layout-shared-validation-v3.py')
shared = importlib.util.module_from_spec(_shared_spec); _shared_spec.loader.exec_module(shared)
QUEUED_ROUTES = (
    ("job['kind']=='diagnostic' and job['diagnostic_timing'] is True",
     "job['kind']=='performance' and job['diagnostic_timing'] is False", 1),
    ("    command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(Path(entry_path).resolve()),\n        '--run','--plan',str(Path(plan_path).resolve()),'--output','{output}']",
     "    command=plan['queue_templates'][plan['lease_provenance']['job_label']]['command']", 1),
    ("len(launch['cores'])==26", "len(launch['cores'])==plan['resources']['cpu_threads']", 1),
)
MAIN_ROUTES = (
    ("    namespace = {'__name__': '__main__', '__file__': str(worker)}",
     "    namespace = {'__name__': '__main__', '__file__': str(worker), '_quality_native_cache_context': quality_native_cache_context, '_quality_initial_reference_records': quality_initial_reference_records}", 1),
    ("Bounded330s SFT worker", "Bounded960s SFT worker", 1),
    ('    from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention',
     '    packed_layer_retention = hot7_context', 1),
    ('    plan = admission(args.plan)', '    plan = admission(args.plan)\n    require_hot_operation(plan)\n    require_layout_data_gate(plan)', 1),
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
    label = 'sft31_native_CPU_layout_hot7_six_' + mode + '_resume_20261008_v1'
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


def layout_validation_closure(plan):
    gate = plan['layout_validation_gate']
    prior.require(gate is not None, 'Actual shared parent full-data validation required')
    return shared.validation_closure(gate)


def require_layout_data_gate(plan):
    layout_validation_closure(plan)
    data = prior.read(plan['layout_validation_gate']['path'])
    prior.require(plan['layout_data_policy'] == prior.read(shared.ADMITTED)['derived_data_policy']
        and data['validation']['manifest_sha256'] == plan['layout_manifest']['sha256']
        and data['validation']['manifest_path'] == plan['layout_manifest']['path'], 'Exact parent data-policy/manifest gate')


@contextmanager
def hot7_context(native, norms, candidate):
    from contextlib import nullcontext
    plan = prior.read(prior.ADMITTED)
    global _ACTIVE_QUALITY_CONTEXT
    validation = prior.read(plan['layout_validation_gate']['path'])['validation']
    original_quality_methods = (native._cpu_input_layout, native._native_prepared, native.cache_readout,
        native.clear_native_marlin_caches, norms.clear_native_marlin_gpu_cache)
    quality_events = []
    native_peak = [0]
    pin = plan['layout_manifest']
    host = layout.mapped_input_layout_cache(native, pin['path'], pin['sha256'], validation) if candidate else nullcontext(None)
    helper_path = prior.HERE/'sft31-native-packed-backward-resume-20261008-cache-v1.py'
    spec = importlib.util.spec_from_file_location('matched_hot7_original_GPU_lifetime', helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    stats = None
    try:
        with host as host_stats:
            with helper.hot_layer_retention(native,norms,tuple(range(53,60)),1960132608,0,59) as (stats,clear):
                stats['CPU_input_storage'] = 'mapped_native_layout' if candidate else 'original_native_layout'
                stats['mapped_CPU_input_layouts'] = host_stats
                stats['common_native_quality_cache_events'] = quality_events
                stats['initial_NLL_reference'] = _INITIAL_REFERENCE_RECEIPT
                @contextmanager
                def quality_scope():
                    prior.require(not native._GPU_CACHE and stats['explicit_update_clears'] in (1,7)
                        and len(quality_events) == (0 if stats['explicit_update_clears']==1 else 1),
                        'Original NLL only at empty initial/final update boundaries')
                    native_peak[0] = max(native_peak[0], native._METRICS['GPU_peak_layer_bytes'])
                    native.clear_native_marlin_caches()
                    active_methods = (native._cpu_input_layout, native._native_prepared, native.cache_readout,
                        native.clear_native_marlin_caches, norms.clear_native_marlin_gpu_cache)
                    native._cpu_input_layout, native._native_prepared, native.cache_readout, native.clear_native_marlin_caches, norms.clear_native_marlin_gpu_cache = original_quality_methods
                    try:
                        yield
                    finally:
                        native_peak[0] = max(native_peak[0], native._METRICS['GPU_peak_layer_bytes'])
                        native.clear_native_marlin_caches()
                        empty = not native._GPU_CACHE and not native._CPU_CACHE and not native._CPU_INPUT_LAYOUT_CACHE and native._CPU_INPUT_LAYOUT_LAYER is None
                        native._cpu_input_layout, native._native_prepared, native.cache_readout, native.clear_native_marlin_caches, norms.clear_native_marlin_gpu_cache = active_methods
                        restored = (native._cpu_input_layout, native._native_prepared, native.cache_readout, native.clear_native_marlin_caches, norms.clear_native_marlin_gpu_cache) == active_methods
                        quality_events.append({'completed_training_traversals':stats['explicit_update_clears'],
                            'original_native_cache_methods_for_scoring':True,'all_caches_empty_after_scoring':empty,
                            'training_cache_methods_restored':restored,'evaluation_not_in_training_cache_counters':True})
                        prior.require(empty and restored, 'Original NLL cache scope strict cleanup/restoration')
                _ACTIVE_QUALITY_CONTEXT = quality_scope
                yield stats,clear
    finally:
        _ACTIVE_QUALITY_CONTEXT = None
        if stats is not None:
            stats['retention_enabled'] = True
            stats['configuration'] = 'hot7'
            stats['maximum_native_current_layer_bytes'] = max(native_peak[0], native._METRICS['GPU_peak_layer_bytes'])


def prepared():
    prior.require(prior.sha(SOURCE) == SOURCE_SHA and prior.sha(LEASE_SOURCE) == LEASE_SHA,
                  'Original selected worker/ancestor ownership helper changed')
    prior.PREP = prior.HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-preparation-v1.json'
    prior.ADMITTED = prior.HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-admitted-plan-v1.json'
    prior.__file__ = str(Path(__file__).resolve())
    prior.instrument_source = instrument_source
    prior.quality_native_cache_context = quality_native_cache_context
    prior.quality_initial_reference_records = quality_initial_reference_records
    prior.queued_leases = queued_leases
    prior.layout_validation_closure = layout_validation_closure
    prior.require_layout_data_gate = require_layout_data_gate
    prior.admission = routed(ORIGINAL_ADMISSION, ADMISSION_ROUTES, vars(prior))[0]
    prior.hot7_context = hot7_context
    prior.require_hot_operation = require_hot_operation
    prior.ORIGINAL_WORKER_SHA = SOURCE_SHA
    prior.LEASE_HELPER_SHA = LEASE_SHA
    prior.main = routed(ORIGINAL_MAIN, MAIN_ROUTES, vars(prior))[0]
    return prior


if __name__ == '__main__':
    prepared().main()
