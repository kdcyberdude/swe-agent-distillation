"""Default-off CPU qualification of the actual immutable-layout cached6 pair."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v3 as inherited

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-cached6-layout-reuse-readout-resume-20261009-'
GPU_PREFIX = 'sft31-current-cached6-layout-reuse-resume-20261009-'
PREP, BOUND, AP, RESULT = (HERE/(PREFIX+x+'-v2.json') for x in
                         ('preparation', 'bound-preparation', 'admitted-plan', 'result'))
PAIR = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_cached6_layout_reuse_pair_resume_20261009_v1'
MF = HERE/(GPU_PREFIX+'manifest-admitted-v1.json')
ROW_SHA = '2149ba52e102297516766c4d9fbbeb492a800bb400a3631c36109f8bb9e8241f'
NATIVE_SHA = '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'
FORK_SHA = '761e5912191c41879db20dbba7bc019f8f6606414789848f06e30d930a07cd9a'
CAP, GROUPS = 16535715840, 240
ARMS = ('candidate', 'control')
require, read, sha, write = inherited.require, inherited.read, inherited.sha, inherited.write
ADAPTER_PROOFS = []


def lift(function, changes=(), **bindings):
    start = len(inherited.ADAPTER_PROOFS)
    adapted = inherited.lift(function, changes, **bindings)
    ADAPTER_PROOFS.extend(inherited.ADAPTER_PROOFS[start:])
    return adapted


def validate_cache(value, arm, rank, *, plan_sha, helper_sha, final_cache):
    """Pure receipt predicates, also exercised on tiny mocks before admission."""
    require(value['rank'] == rank and value['mode'] == arm and value['completed'] is True
            and value['plan_sha256'] == plan_sha and value['helper_sha256'] == helper_sha
            and value['native_source_sha256'] == NATIVE_SHA
            and value['original_functions_restored'] is True
            and value['no_new_GPU_cache_or_FSDP_scheduler'] is True
            and value['no_numerical_or_quality_promotion'] is True,
            'Actual completed cache receipt/source/restoration')
    s = value['stats']
    require(s['methods_restored'] is s['full_native_source_inverse'] is True
            and all(s[k] == 0 for k in ('new_collectives', 'new_CUDA_streams', 'new_CUDA_synchronizations'))
            and s['new_repack_arithmetic'] is False, 'Lifetime-only cache contract')
    require(final_cache['CPU_prepared_bytes'] == 0 and final_cache['CPU_prepared_mirror_enabled'] is False
            and final_cache['GPU_peak_layer_bytes'] <= 306561024,
            'Original GPU preparation/mirror residency preserved')
    if arm == 'candidate':
        require(s['enabled'] is True and s['scope'] == 'all240_immutable_original_CPU_input_layouts'
                and s['cap_bytes'] == s['maximum_CPU_layout_bytes'] == CAP
                and s['maximum_entries'] == GROUPS and s['immutable_versions_unchanged'] is True
                and s['owned_cache_empty_after_close'] is True and s['cache_cleanup_owner'] == 'candidate_context'
                and s['executed_native_layout_fork_sha256'] == FORK_SHA,
                'All240 exact immutable candidate layouts released')
        before = s['cache_before_close']
        require(before['CPU_input_layout_bytes'] == before['CPU_input_peak_layout_bytes'] == CAP
                and before['CPU_input_layout_entries'] == before['CPU_input_layout_misses'] == GROUPS
                and before['CPU_input_layer_evictions'] == 0
                and final_cache['CPU_input_layout_bytes'] == final_cache['CPU_input_layout_entries'] == 0
                and final_cache['CPU_input_layout_layer'] is None,
                'Real cached-byte coverage and post-export cleanup')
    else:
        require(arm == 'control' and s['enabled'] is False and s['scope'] == 'original_one_current_layer'
                and s['cap_bytes'] == 306561024 and s['cache_cleanup_owner'] == 'original_native_lifecycle'
                and all(s[k] is None for k in ('maximum_CPU_layout_bytes', 'maximum_entries',
                    'immutable_versions_unchanged', 'owned_cache_empty_after_close'))
                and final_cache['CPU_input_peak_layout_bytes'] <= 306561024,
                'Control keeps original lifecycle, candidate-owned fields unknown')
    return value


def cache_receipt(path, rank, arm, plan, runtime):
    return validate_cache(read(path/f'layout-reuse-rank{rank}.json'), arm, rank,
        plan_sha=sha(HERE/(GPU_PREFIX+'admitted-plan-v1.json')),
        helper_sha=plan['source_sha256'][str(HERE/(GPU_PREFIX+'helper-v1.py'))],
        final_cache=runtime['original_native_final_cache'])


def build_helpers():
    """Adapt source functions only; no actual result or payload is read here."""
    spec = importlib.util.spec_from_file_location('current_layout_gpu_worker', HERE/(GPU_PREFIX+'worker-v1.py'))
    gpu = importlib.util.module_from_spec(spec); spec.loader.exec_module(gpu)
    closed = lift(inherited.old.closed, (('<=2700', '<=1440'),))
    witness = lift(inherited.old.witness, PAIR=PAIR)
    outer = lift(inherited.old.outer, (
        ("job['timeout_seconds']==2700", "job['timeout_seconds']==1440"),
        ('MATCHED_WARM_CHECKPOINT_CACHED6_LOADER_ONLY_PAIR_COMPLETED_PENDING_CPU_QUALIFICATION',
         'CURRENT_CACHED6_LAYOUT_REUSE_PAIR_COMPLETED_PENDING_CPU_SEMANTIC_PERFORMANCE_QUALIFICATION'),
        ("summary['same_six_update_schedule'] is True", "summary['same_six_update_schedule'] is True and summary['both_row_only_initializer'] is True and summary['CPU_layout_reuse_candidate'] is True"),
        ("summary['controller_seconds']<=2620", "summary['controller_seconds']<=1380"),
    ), gpu=gpu, PAIR=PAIR, closed=closed)
    # Keep the complete existing initializer proof; only its arm condition changes.
    child_changes = [(p['before'], p['after'].replace("result['heldout_quality'] is None", "'heldout_quality' not in result"))
                     for p in inherited.original_child_seams]
    child_changes += [
        ('sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py', GPU_PREFIX+'worker-v1.py'),
        ("receipt['whole_child_wall_seconds']<=1235", "receipt['whole_child_wall_seconds']<=635"),
        ('    runtimes=[]', '    runtimes=[]; cache_receipts=[]'),
        ("        if arm=='candidate': expected=gpu.initializer_only_source(expected)",
         '        expected=gpu.original.initializer_only_source(expected)'),
        ("runtime['executed_SFT_source_sha256']==hashlib.sha256(expected.encode()).hexdigest()\n                and runtime['original_selected_control_source_exact'] is (arm=='control')",
         "runtime['executed_SFT_source_sha256']==hashlib.sha256(expected.encode()).hexdigest()"),
        ("        if arm=='candidate':\n            initialized=", "        if arm in ARMS:\n            initialized="),
        ("        state=read(path/f'rank{rank}.training-state.json');header,_=stats.safetensors_header(path/f'rank{rank}.gradients.safetensors')",
         "        cache_receipts.append(cache_receipt(path,rank,arm,plan,runtime))\n        state=read(path/f'rank{rank}.training-state.json');header,_=stats.safetensors_header(path/f'rank{rank}.gradients.safetensors')"),
        ('exports=state_proofs,runtimes=runtimes)', 'exports=state_proofs,runtimes=runtimes,cache_receipts=cache_receipts)'),
    ]
    child = lift(inherited.old.child, child_changes, gpu=gpu, PAIR=PAIR,
        protocol=inherited.protocol, export=inherited.export, witness=witness,
        quality_reference=inherited.quality_reference, cache_receipt=cache_receipt)
    # Both current arms use the old row-only candidate implementation and pilot.
    pilot = lift(inherited.first.pilot_reuse, (
        ("old.PAIR/'worker'/arm/'result.json'", "old.PAIR/'worker'/'candidate'/'result.json'"),
        ("prior['performance'][arm]", "prior['performance']['candidate']"),
        ("old.PAIR/'worker'/arm/f'packed-retention-rank{rank}.json'", "old.PAIR/'worker'/'candidate'/f'packed-retention-rank{rank}.json'"),
        ("final_metadata_hashes_equal=[a['metadata_sha256']==b['metadata_sha256'] for a,b in zip(prior['full_export_proofs'][arm],item['exports'])]",
         "final_metadata_hashes_equal=[a['metadata_sha256']==b['metadata_sha256'] for a,b in zip(prior['full_export_proofs']['candidate'],item['exports'])]"),
        ("final_local_tensor_hashes_equal=[a['local_tensor_sha256']==b['local_tensor_sha256'] for a,b in zip(prior['full_export_proofs'][arm],item['exports'])]",
         "final_local_tensor_hashes_equal=[a['local_tensor_sha256']==b['local_tensor_sha256'] for a,b in zip(prior['full_export_proofs']['candidate'],item['exports'])]"),
    ))
    isolation = lift(inherited.first.isolation, (
        ("datetime.fromisoformat(receipt['started_utc'])", "datetime.fromisoformat(read(PAIR/'launch.json')['started_utc'])"),
    ), PAIR=PAIR)
    return gpu, outer, child, pilot, isolation


def analyze(binding, host_work):
    gpu, outer, child, pilot, isolation = build_helpers()
    require(binding == dict(job=str(PAIR), admitted_plan=str(gpu.AP), manifest=str(MF)),
            'Exact actual current cache pair binding')
    plan, job, launch, receipt, summary = outer(binding)
    require(job['command'] == [str(ROOT/'benchmarks/.venv/bin/python'),
        str(HERE/(GPU_PREFIX+'controller-v1.py')), '--run', '--plan', str(gpu.AP), '--output', '{output}'],
        'Exact current outer controller/AP command')
    source_proof = read(HERE/(GPU_PREFIX+'source-proof-v1.json'))
    require(source_proof['whole_native_source_inverse'] is True
            and source_proof['same_row_only_training_source_both_arms'] is True
            and source_proof['original_SFT_row_only_source_sha256'] == ROW_SHA
            and source_proof['native_layout_fork_sha256'] == FORK_SHA
            and source_proof['unchanged_native_prepare_gpu_cache_fsdp_optimizer_math'] is True,
            'Pinned entire native/cache and training inverse proofs')
    hs = importlib.util.spec_from_file_location('current_layout_helper', HERE/(GPU_PREFIX+'helper-v1.py'))
    helper = importlib.util.module_from_spec(hs); hs.loader.exec_module(helper)
    native_path = Path(source_proof['native_source']['path'])
    require(sha(native_path) == NATIVE_SHA and hashlib.sha256(helper.fork_source(native_path.read_text()).encode()).hexdigest() == FORK_SHA,
            'Actual whole native source inverse before receipt qualification')
    items = {arm: child(arm, plan, job, launch) for arm in ARMS}
    require(summary['arm_receipts'] == [items[a]['receipt'] for a in ARMS]
            and datetime.fromisoformat(items['candidate']['receipt']['finished_utc']) <= datetime.fromisoformat(items['control']['receipt']['started_utc']),
            'Actual ordered complete nonoverlapping arms')
    a, b = [items[arm]['result'] for arm in ('control', 'candidate')]
    require(all(a[k] == b[k] for k in inherited.old.IDENTITY)
            and items['control']['protocol'] == items['candidate']['protocol'], 'Same current objective/hardware/workload')
    reused = pilot(plan, items)
    require(all(all(x['initial_adapter_hashes_equal']) for x in reused['floating_state_diagnostics'].values()),
            'Same represented seed7 initial adapters for scoped pilot reuse')
    reused.update(arm_mapping={arm: 'old_row_only_candidate' for arm in ARMS},
        cache_immutable_source_and_actual_versions_verified=True,
        scope='Earned original implementation pilot reused only after both actual row-only sources, initializer, immutable original CPU layouts, six-update protocol and complete adapter/Adam exports match the declared contract. No fresh NLL or equivalent-quality crossing.')
    isolated = isolation(host_work, binding, plan, receipt, items)
    loops = {arm: items[arm]['result']['measured_loop'] for arm in ARMS}
    require(all(x['updates'] == 6 and x['input_tokens'] == 58910 and x['target_tokens'] == 2365 for x in loops.values()),
            'Exact six-update loop denominators')
    whole = {arm: items[arm]['receipt']['whole_child_wall_seconds'] for arm in ARMS}
    worker_bytes = sum(p.stat().st_size for p in (PAIR/'worker').rglob('*') if p.is_file())
    require(worker_bytes <= 2*2**30, 'Actual final original2GiB worker artifact cap')
    return dict(schema='sft31_current_cached6_immutable_layout_performance_readout_v2',
        created_utc=datetime.now(timezone.utc).isoformat(), status='ISOLATED_CURRENT_LAYOUT_PAIR_WITH_SCOPED_EARNED_PILOT_REUSE',
        operation=binding, automatic_promotion=False, performance_qualified=True,
        quality_qualified=True, training_quality_qualified=True, fresh_training_quality_qualified=False,
        numerical_qualified=False, broader_quality_qualified=False, physics_limit=False,
        performance_qualification_status='FRESH_CURRENT_ROW_ONLY_MATCHED_PAIR_SINGLE_CANDIDATE_FIRST_OBSERVATION',
        pilot_quality_reuse=reused, concurrent_host_work=isolated, original_protocol=items['control']['protocol'],
        full_export_proofs={arm: items[arm]['exports'] for arm in ARMS},
        layout_receipts={arm: items[arm]['cache_receipts'] for arm in ARMS},
        initializer_exact_state_proof_reused=plan['earned_initializer_state_proof'],
        source_adapter_proofs=ADAPTER_PROOFS,
        inherited_control_flag_scope='Runtime original_selected_control_source_exact is inherited mode metadata; neither its Boolean nor its name qualifies actual source. Both executed SHA2149... are verified.',
        performance={arm: loops[arm] for arm in ('control', 'candidate')}, whole_child_wall_seconds=whole,
        outer_pair_wall_seconds=receipt['wall_seconds'], outer_pair_receipt=receipt,
        arms={arm: dict(job=str(PAIR), worker=str(PAIR/'worker'/arm), receipt=items[arm]['receipt']) for arm in ARMS},
        checkpoint_conditioning={arm: items[arm]['receipt']['checkpoint_conditioning'] for arm in ARMS},
        complete_child_board_energy={arm: items[arm]['receipt']['complete_child_board_energy'] for arm in ARMS},
        improvement=dict(loop_throughput_pct=100*(loops['candidate']['input_tokens_per_second']/loops['control']['input_tokens_per_second']-1),
            whole_child_time_reduction_pct=100*(1-whole['candidate']/whole['control']),
            loop_energy_reduction_pct=100*(1-loops['candidate']['joules']/loops['control']['joules']) if all(x['joules'] is not None for x in loops.values()) else None),
        resource_utilization_reference=dict(useful_MFU_percent_nominal_dense_BF16=2.557775718615125,
            nominal_dense_BF16_TFLOPs=1124.1, actual_instruction_utilization=None,
            measured_current_candidate_useful_MFU_percent=loops['candidate']['estimated_mfu_pct_of_nominal_dense_bf16'],
            scope='Historical current-qualified useful-MFU reference only; fresh paired gain uses its current row-only control. GPU DRAM/PCIe utilization and hardware ceiling are unknown. Speed follows improved useful resource use; no workload or timing-scope shortcut.'),
        prior_tenfold_wall_time_interpretation=dict(superseded=True, active_time_target=None,
            scope='User clarified utilization/communication optimization, not a forced10x whole-child budget. Frozen older roadmap/preparation is retained as historical evidence.'),
        equivalent_quality_observation=None, bandwidth_utilization=None, final_worker_bytes=worker_bytes,
        limits='Fresh row-only control only for paired gain. Single candidate-first warm-cache pair, not repeated/counterbalanced confidence. Useful MFU is useful-model-equivalent work over nominal denseBF16; loop excludes setup/warmup/export; child includes launch-to-exit, excludes conditioning and heldout evaluation. Board energy is selected GPUs including wait/idle, excludes CPU/RAM/PSU. No fresh numerical/NLL/broader/TTQ or hardware-limit claim.')


def admission(path):
    require(Path(path).resolve() == AP, 'Exact new CPU admitted plan')
    bound, plan = read(BOUND), read(path)
    require(set(plan) == set(bound)|{'root_source_admission'} and bound['default_off'] is True
            and bound['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True,
            'Root admission of actual closed output binding')
    require(all(plan[k] == v for k, v in bound.items() if k not in ('default_off', 'dispatch_allowed', 'source_sha256')),
            'Protected bound outputs/scopes/qualification')
    root = plan['root_source_admission']; require(sha(root['path']) == root['sha256'], 'Root CPU review pin')
    require(plan['source_sha256'] == {**bound['source_sha256'], str(BOUND): sha(BOUND), root['path']: root['sha256']},
            'Exact closed CPU source admission closure')
    for name, digest in plan['source_sha256'].items(): require(sha(name) == digest, 'CPU source drift: '+name)
    for name, digest in plan['actual_outputs'].items(): require(sha(name) == digest, 'Bound closed metadata changed: '+name)
    return plan


def main():
    cli = argparse.ArgumentParser(); cli.add_argument('--run', action='store_true'); cli.add_argument('--plan', type=Path); cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if not args.run: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.output == RESULT and not RESULT.exists()
            and sorted(os.sched_getaffinity(0)) == [44] and not os.environ.get('CUDA_VISIBLE_DEVICES')
            and all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Append-only CPU44/math1 admitted readout')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); signal.alarm(180); start = time.monotonic()
    plan = admission(args.plan); result = analyze(plan['operation'], plan['concurrent_host_work'])
    result['CPU_resources'] = dict(affinity=[44], math_threads=1, seconds=time.monotonic()-start,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, framework_imports=0, GPU_calls=0)
    require(not any(x in sys.modules for x in ('torch', 'transformers', 'vllm')), 'No framework imports')
    result['evidence_SHA256'] = {**plan['source_sha256'], **plan['actual_outputs'], str(AP): sha(AP)}
    require(len(json.dumps(result)) < 2*2**20, 'Compact metadata result')
    write(RESULT, result); signal.alarm(0); print(result['status'])


if __name__ == '__main__': main()
