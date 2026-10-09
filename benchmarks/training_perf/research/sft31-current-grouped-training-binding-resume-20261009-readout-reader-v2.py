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
PREFIX = 'sft31-current-grouped-training-binding-resume-20261009-readout-'
GPU_PREFIX = 'sft31-current-grouped-training-binding-resume-20261009-'
CPU_HELPER = HERE/'sft31-current-cached6-layout-reuse-resume-20261009-helper-v1.py'
PREP, BOUND, AP, RESULT = (HERE/(PREFIX+x+'-v2.json') for x in
                         ('preparation', 'bound-preparation', 'admitted-plan', 'result'))
PAIR = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_grouped_training_binding_pair_resume_20261009_v2'
MF = HERE/(GPU_PREFIX+'manifest-admitted-v2.json')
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
            and value['original_packed_cache_and_FSDP_scheduler_unchanged'] is True
            and value['CPU_layout_reuse_both_arms'] is True
            and value['no_numerical_or_quality_promotion'] is True,
            'Actual completed cache receipt/source/restoration')
    s = value['stats']
    require(s['methods_restored'] is s['full_native_source_inverse'] is True
            and all(s[k] == 0 for k in ('new_collectives', 'new_CUDA_streams', 'new_CUDA_synchronizations'))
            and s['new_repack_arithmetic'] is False, 'Lifetime-only cache contract')
    require(final_cache['CPU_prepared_bytes'] == 0 and final_cache['CPU_prepared_mirror_enabled'] is False
            and final_cache['GPU_peak_layer_bytes'] <= 306561024,
            'Original GPU preparation/mirror residency preserved')
    if arm in ARMS:  # Exact240-layout current baseline in both arms.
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
    # Both current arms require the exact qualified240-layout lifecycle.
    return value


def validate_grouped(value, arm, rank, *, plan_sha, binding_sha, model_fork_sha, native_fork_sha):
    require(value['rank']==rank and value['mode']==arm and value['plan_sha256']==plan_sha
        and value['binding_sha256']==binding_sha and value['actual_training_hits_qualified'] is False
        and value['original_percall_dense_inputVJP_unchanged'] is value['LoRA_and_FSDP_scheduler_unchanged'] is True,
        'Actual group-binding receipt rank/arm/source and honest observer scope')
    s=value['stats'];r=s['reuse'];enabled=(arm=='candidate')
    require(s['enabled'] is r['enabled'] is enabled and s['model_source_inverse'] is True
        and s['model_original_sha256']=='299f43aa238020eee25c1c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7'
        and s['model_fork_sha256']==model_fork_sha and s['installed_MLPs']==60
        and s['policy_parameter_and_module_identity_unchanged'] is s['MLP_methods_restored'] is True
        and s['original_percall_dense_inputVJP_unchanged'] is s['LoRA_and_FSDP_scheduler_unchanged'] is True,
        'Original sixty MLPs, parameters, source inverse, dense input VJP and cleanup')
    require(r['source_inverse'] is r['methods_restored'] is r['retained_cache_empty_after_close'] is True
        and r['original_native_source_sha256']==NATIVE_SHA and r['source_guard_failures']==0
        and r['executed_native_fork_sha256']==(native_fork_sha if enabled else NATIVE_SHA)
        and r['new_VJP_arithmetic'] is False, 'Exact native arithmetic source and empty restored sibling cache')
    names=('logical_slice_calls','full_group_GEMMs','sibling_hits','input_guard_misses','lifecycles',
        'maximum_retained_sibling_bytes','input_pairs_checked','same_input_pairs','interrupted_lifecycles','completed_lifecycles')
    require(all(type(r[k]) is int and r[k]>=0 for k in names), 'Real nonnegative integer counters')
    interruptions=r['interrupted_call_counts'];types=s['interrupted_exception_types']
    require(set(interruptions)<={'0','1','2'} and all(type(v) is int and v>0 for v in interruptions.values())
        and set(types)<={'_StopRecomputationError'} and all(type(v) is int and v>0 for v in types.values())
        and sum(interruptions.values())==sum(types.values())==r['interrupted_lifecycles'],
        'Only real original checkpoint early-stop interruptions; other exceptions reject')
    require(r['lifecycles']==r['completed_lifecycles']+r['interrupted_lifecycles']
        and r['logical_slice_calls']==2*r['completed_lifecycles']+sum(int(k)*v for k,v in interruptions.items())
        and r['full_group_GEMMs']+r['sibling_hits']==r['logical_slice_calls']
        and r['input_pairs_checked']==r['completed_lifecycles']+interruptions.get('2',0)
        and r['same_input_pairs']<=r['input_pairs_checked'] and r['logical_slice_calls']>0,
        'Actual complete/partial lifecycle, slice and full-GEMM conservation')
    require(r['maximum_retained_sibling_bytes']<=44040192
        and (r['sibling_hits']==r['same_input_pairs'] and r['input_guard_misses']==r['input_pairs_checked']-r['same_input_pairs'] if enabled
             else r['sibling_hits']==r['input_guard_misses']==r['maximum_retained_sibling_bytes']==0),
        'Candidate only same immutable-X sibling hits, strict44MB bound; control full computation')
    pairs=r['actual_input_pairs'];require(len(pairs)==min(12,r['input_pairs_checked']), 'Bounded actual input identity coverage')
    generations=[]
    for p in pairs:
        generations.append(p['generation']);a,b=p['first'],p['second'];group=p['group']
        require(type(p['generation']) is int and p['generation']>0 and len(group)==3 and tuple(group[2])==(43008,5376)
            and len(group[1])==2 and tuple(a['slice'])==(0,21504) and tuple(b['slice'])==(21504,43008),
            'Actual ordered gate/up group/generation/slices')
        for item in (a,b):
            stamp=item['input_identity'];require(len(stamp)==9 and len(stamp[4])==len(stamp[5])
                and stamp[4][-1]==5376 and 0<stamp[4][-2]<=1024 and stamp[7]=='torch.bfloat16'
                and stamp[8].startswith('cuda:') and all(type(stamp[i]) is int and stamp[i]>=0 for i in (0,1,2,3,6)),
                'Actual scalar CUDA represented-input layout/pointer/offset/version')
        require(type(p['same_input']) is bool and p['same_input']==(a['input_identity']==b['input_identity']),
            'Recorded immutable input equality is derived from actual identity')
    require(generations==sorted(set(generations)), 'Distinct increasing real tile generations')
    return value


def cache_receipt(path, rank, arm, plan, runtime):
    layout=validate_cache(read(path/f'layout-reuse-rank{rank}.json'),arm,rank,
        plan_sha=sha(HERE/(GPU_PREFIX+'admitted-plan-v2.json')),helper_sha=plan['source_sha256'][str(CPU_HELPER)],
        final_cache=runtime['original_native_final_cache'])
    binding_spec=importlib.util.spec_from_file_location('grouped_binding_receipt_source',HERE/(GPU_PREFIX+'helper-v1.py'))
    binding=importlib.util.module_from_spec(binding_spec);binding_spec.loader.exec_module(binding)
    reuse_spec=importlib.util.spec_from_file_location('grouped_reuse_receipt_source',HERE/(GPU_PREFIX+'reuse-helper-v1.py'))
    reuse=importlib.util.module_from_spec(reuse_spec);reuse_spec.loader.exec_module(reuse)
    model_fork,_=binding.mlp_source_fork(binding.MODEL.read_text());native_path=ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    grouped=validate_grouped(read(path/f'grouped-training-binding-rank{rank}.json'),arm,rank,
        plan_sha=sha(HERE/(GPU_PREFIX+'admitted-plan-v2.json')),binding_sha=plan['source_sha256'][str(HERE/(GPU_PREFIX+'helper-v1.py'))],
        model_fork_sha=hashlib.sha256(model_fork.encode()).hexdigest(),native_fork_sha=hashlib.sha256(reuse.fork_source(native_path.read_text()).encode()).hexdigest())
    return dict(layout=layout,grouped=grouped)


def qualified_current_pilot(plan,items,pilot):
    current=plan['current_candidate_binding'];require(sha(current['admitted_plan']['path'])==current['admitted_plan']['sha256']
        and sha(current['qualified_readout']['path'])==current['qualified_readout']['sha256'],'Exact prior current-cache AP/readout')
    prior_plan=read(current['admitted_plan']['path']);prior=read(current['qualified_readout']['path'])
    require(prior['performance_qualified'] is prior['pilot_quality_reuse']['scoped_reuse_supported'] is True
        and prior['fresh_training_quality_qualified'] is prior['numerical_qualified'] is prior['broader_quality_qualified'] is False
        and Path(prior['operation']['admitted_plan'])==Path(current['admitted_plan']['path']), 'Actual current qualified implementation/pilot chain')
    require(plan['pilot_quality_reuse']['source']==current['qualified_readout']
        and plan['pilot_quality_reuse']['candidate_not_yet_qualified'] is True
        and plan['original_quality_policy']=={**prior_plan['original_quality_policy'],
          'active_in_this_experiment':False,'scope':'Retained earned-pilot reuse evidence only; original current cached6 worker argv has no new NLL/quality forwards.'},
        'Explicit new pilot declaration and inactive quality metadata; original policy unchanged')
    declaration={**plan,'pilot_quality_reuse':prior_plan['pilot_quality_reuse'],'original_quality_policy':prior_plan['original_quality_policy']}
    reused=pilot(declaration,items)
    reused['current_qualified_chain']=current
    reused['declaration_adapter_scope']='Only verifier declaration restored from exact pinned current AP; runtime/new plan remains unchanged and explicit source/state/cache joins are required.'
    return reused


def build_helpers():
    """Adapt source functions only; no actual result or payload is read here."""
    spec = importlib.util.spec_from_file_location('current_layout_gpu_worker', HERE/(GPU_PREFIX+'worker-v2.py'))
    gpu = importlib.util.module_from_spec(spec); spec.loader.exec_module(gpu)
    closed = lift(inherited.old.closed, (('<=2700', '<=1440'),))
    witness = lift(inherited.old.witness, PAIR=PAIR)
    outer = lift(inherited.old.outer, (
        ("job['timeout_seconds']==2700", "job['timeout_seconds']==1440"),
        ('MATCHED_WARM_CHECKPOINT_CACHED6_LOADER_ONLY_PAIR_COMPLETED_PENDING_CPU_QUALIFICATION',
         'CURRENT_GROUPED_TRAINING_BINDING_PAIR_COMPLETED_PENDING_CPU_GRADIENT_STATE_PERFORMANCE_QUALIFICATION'),
        ("summary['same_six_update_schedule'] is True", "summary['same_six_update_schedule'] is True and summary['both_row_only_initializer'] is True and summary['CPU_layout_reuse_both_arms'] is True and summary['grouped_forward_reuse_candidate'] is True"),
        ("summary['controller_seconds']<=2620", "summary['controller_seconds']<=1380"),
    ), gpu=gpu, PAIR=PAIR, closed=closed)
    # Keep the complete existing initializer proof; only its arm condition changes.
    child_changes = [(p['before'], p['after'].replace("result['heldout_quality'] is None", "'heldout_quality' not in result"))
                     for p in inherited.original_child_seams]
    child_changes += [
        ('sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py', GPU_PREFIX+'worker-v2.py'),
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
        str(HERE/(GPU_PREFIX+'controller-v2.py')), '--run', '--plan', str(gpu.AP), '--output', '{output}'],
        'Exact current outer controller/AP command')
    revision=plan['namespace_only_revision'];nested=revision['actual_nested_namespace_regression']
    require(nested['path']==str(HERE/(GPU_PREFIX+'nested-namespace-source-proof-v2.json'))
        and nested['sha256']=='efbcb3b9acd2df968e9dc03c6f2c03bf9dd7540fcea7efc6904e73ec68aae904'
        and sha(nested['path'])==nested['sha256'],'Exact root namespace-only v2 source regression')
    namespace_proof=read(nested['path'])
    require(namespace_proof['results']['v1']['reproduced_original_NameError'] is True
        and namespace_proof['results']['v2']['installer_resolves_in_actual_nested_globals'] is True
        and namespace_proof['results']['v2']['original_initializer_reached'] is True
        and namespace_proof['results']['v2']['events']==['original_setup','grouped_install','original_init']
        and namespace_proof['source_sha256'][str(HERE/(GPU_PREFIX+'worker-v2.py'))]==sha(gpu.__file__),
        'V1 pre-init failure retained, actual v2 nested namespace reaches original initializer')
    require(plan['source_inverse']['original_SFT_row_only_source_both_arms_SHA256']==ROW_SHA,
        'Exact unchanged original cached6 SFT source despite namespace-only route revision')
    source_proof=read(HERE/(GPU_PREFIX+'source-proof-v1.json'))
    require(all(source_proof['checks'][k] is True for k in ('actual_sixty_MLP_install_and_object_identity',
        'complementary_sibling_hit_and_control_recompute','original_early_stop_rethrown_and_cache_cleared',
        'input_version_change_recomputes_without_stale_hit','outside_generation_original_delegate',
        'all_MLP_native_methods_restored','original_run_complete_inverse','controller_complete_inverse',
        'original_row_initializer_route_unchanged','original_inputVJP_function_source_unchanged'))
        and all(source_proof['source_inverses'][k] is True for k in ('model','native','original_run','original_controller')),
        'Pinned complete source and actual virtual binding regressions, not GPU training proof')
    hs=importlib.util.spec_from_file_location('current_cpu_layout_helper',CPU_HELPER);helper=importlib.util.module_from_spec(hs);hs.loader.exec_module(helper)
    native_path=ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    require(sha(native_path)==NATIVE_SHA and hashlib.sha256(helper.fork_source(native_path.read_text()).encode()).hexdigest()==FORK_SHA,
        'Original qualified CPU layout byte inverse, unchanged in both arms')
    items = {arm: child(arm, plan, job, launch) for arm in ARMS}
    require(summary['arm_receipts'] == [items[a]['receipt'] for a in ARMS]
            and datetime.fromisoformat(items['candidate']['receipt']['finished_utc']) <= datetime.fromisoformat(items['control']['receipt']['started_utc']),
            'Actual ordered complete nonoverlapping arms')
    a, b = [items[arm]['result'] for arm in ('control', 'candidate')]
    require(all(a[k] == b[k] for k in inherited.old.IDENTITY)
            and items['control']['protocol'] == items['candidate']['protocol'], 'Same current objective/hardware/workload')
    reused = qualified_current_pilot(plan, items, pilot)
    require(all(all(x['initial_adapter_hashes_equal']) for x in reused['floating_state_diagnostics'].values()),
            'Same represented seed7 initial adapters for scoped pilot reuse')
    reused.update(arm_mapping={arm: 'old_row_only_candidate' for arm in ARMS},
        cache_immutable_source_and_actual_versions_verified=True,grouped_output_identity_generation_and_actual_cleanup_verified=True,
        scope='Earned original implementation pilot reused only after both actual row-only sources, initializer, immutable original CPU layouts, explicit same-X grouped source/lifecycle and percall original dense VJP, six-update protocol and complete adapter/Adam exports match the declared contract. No fresh NLL or equivalent-quality crossing.')
    isolated = isolation(host_work, binding, plan, receipt, items)
    loops = {arm: items[arm]['result']['measured_loop'] for arm in ARMS}
    require(all(x['updates'] == 6 and x['input_tokens'] == 58910 and x['target_tokens'] == 2365 for x in loops.values()),
            'Exact six-update loop denominators')
    whole = {arm: items[arm]['receipt']['whole_child_wall_seconds'] for arm in ARMS}
    worker_bytes = sum(p.stat().st_size for p in (PAIR/'worker').rglob('*') if p.is_file())
    require(worker_bytes <= 2*2**30, 'Actual final original2GiB worker artifact cap')
    return dict(schema='sft31_current_grouped_forward_training_binding_performance_readout_v2',
        created_utc=datetime.now(timezone.utc).isoformat(), status='ISOLATED_CURRENT_GROUPED_REUSE_PAIR_WITH_SCOPED_EARNED_PILOT_REUSE',
        operation=binding, automatic_promotion=False, performance_qualified=True,
        quality_qualified=True, training_quality_qualified=True, fresh_training_quality_qualified=False,
        numerical_qualified=False, broader_quality_qualified=False, physics_limit=False,
        performance_qualification_status='FRESH_CURRENT_ROW_ONLY_MATCHED_PAIR_SINGLE_CANDIDATE_FIRST_OBSERVATION',
        pilot_quality_reuse=reused, concurrent_host_work=isolated, original_protocol=items['control']['protocol'],
        full_export_proofs={arm: items[arm]['exports'] for arm in ARMS},
        layout_receipts={arm: [x['layout'] for x in items[arm]['cache_receipts']] for arm in ARMS},
        grouped_receipts={arm: [x['grouped'] for x in items[arm]['cache_receipts']] for arm in ARMS},
        grouped_counter_scope='Actual aggregate warmup plus six-update forward/recompute; first12input pairs only. No per-update hit attribution or hardware bandwidth inference.',
        initializer_exact_state_proof_reused=plan['earned_initializer_state_proof'],
        source_adapter_proofs=ADAPTER_PROOFS,namespace_only_revision=revision,
        prior_v1_failure_scope='Pre-init namespace failure, no complete performance/numerical training result; retained separately.',
        inherited_control_flag_scope='Runtime original_selected_control_source_exact is inherited mode metadata; neither its Boolean nor its name qualifies actual source. Both executed SHA2149... are verified.',
        performance={arm: loops[arm] for arm in ('control', 'candidate')}, whole_child_wall_seconds=whole,
        outer_pair_wall_seconds=receipt['wall_seconds'], outer_pair_receipt=receipt,
        arms={arm: dict(job=str(PAIR), worker=str(PAIR/'worker'/arm), receipt=items[arm]['receipt']) for arm in ARMS},
        checkpoint_conditioning={arm: items[arm]['receipt']['checkpoint_conditioning'] for arm in ARMS},
        complete_child_board_energy={arm: items[arm]['receipt']['complete_child_board_energy'] for arm in ARMS},
        improvement=dict(loop_throughput_pct=100*(loops['candidate']['input_tokens_per_second']/loops['control']['input_tokens_per_second']-1),
            whole_child_time_reduction_pct=100*(1-whole['candidate']/whole['control']),
            loop_energy_reduction_pct=100*(1-loops['candidate']['joules']/loops['control']['joules']) if all(x['joules'] is not None for x in loops.values()) else None),
        resource_utilization_reference=dict(useful_MFU_percent_nominal_dense_BF16=5.154698727411245,
            nominal_dense_BF16_TFLOPs=1124.1, actual_instruction_utilization=None,
            measured_current_candidate_useful_MFU_percent=loops['candidate']['estimated_mfu_pct_of_nominal_dense_bf16'],
            scope='Pinned current-qualified CPU-layout baseline useful-MFU reference only; fresh paired gain uses its matching CPU-layout control. GPU DRAM/PCIe utilization and hardware ceiling are unknown. Speed follows improved useful resource use; no workload or timing-scope shortcut.'),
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
