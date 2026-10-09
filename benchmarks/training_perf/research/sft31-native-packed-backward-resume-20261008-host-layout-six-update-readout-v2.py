"""Held hot7 full-state/ownership/cap readout; original bytes remain diagnostics."""
from datetime import datetime
from pathlib import Path
import os
import importlib.util

import sft31_packed_gpu_retention_readout_resume_20261008 as prior
_path = Path(__file__).resolve().parent / 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-worker-v1.py'
_spec = importlib.util.spec_from_file_location('sft31_host_layout_training_worker_frozen', _path)
worker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(worker)

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '115baace53160ad745fffca45143160df1d06b2685ad4c5d574d061ed4e1cf54'
ORIGINAL_BINDING = prior.expected_binding
ORIGINAL_MAIN = prior.main
RAW_ACTUAL_JOB = prior.actual_job
ACTUAL_JOB_ROUTES = (
    ("('default_off', 'dispatch_allowed', 'source_sha256')", "('default_off', 'dispatch_allowed', 'source_sha256', 'layout_validation_gate')", 1),
    ("review['path']:review['sha256']}, 'Exact root GPU source closure')", "review['path']:review['sha256'], **worker.layout_validation_closure(plan)}, 'Exact root GPU source closure')", 1),
    ("mf['kind'] == 'diagnostic' and mf['diagnostic_timing'] is True", "mf['kind'] == 'performance' and mf['diagnostic_timing'] is False", 1),
    ("    template = prep['queue_templates'][job.name]",
     "    template = prep['queue_templates'][job.name]\n    require(plan['manifest_admission'] == {'template_default_off': True, 'actual_default_off': False, 'template_dispatch_allowed': True, 'actual_dispatch_allowed': True, 'other_non_source_fields_unchanged': True}, 'Explicit protected manifest admission schema')\n    require(template['default_off'] is True and mf['default_off'] is False and template['dispatch_allowed'] is mf['dispatch_allowed'] is True, 'Declared actual manifest admission flag')\n    template = {**template, 'default_off': False}", 1),
)
prior.worker = worker
worker.routed(RAW_ACTUAL_JOB, ACTUAL_JOB_ROUTES, vars(prior))
RAW_PAIR = prior.pair
PAIR_ROUTES = (
    ("range(2)", "range(7)", 2),
    ("len(rows) == 2 and [(x['repetition'],x['warmup'],x['optimizer_step']) for x in rows] == [(0,True,1),(1,False,1)]",
     "len(rows) == 7 and [(x['repetition'],x['warmup'],x['optimizer_step']) for x in rows] == [(i,i==0,max(1,i)) for i in range(7)]", 1),
    ("runtime['stats']['explicit_update_clears'] == 2", "runtime['stats']['explicit_update_clears'] == 7", 1),
    ("struct.unpack('<f',stream.read(4))[0] == 1.", "struct.unpack('<f',stream.read(4))[0] == 6.", 1),
    ("ONE_COMPLETE_UPDATE_PAIR_ASSESSED", "SIX_CHANGING_UPDATE_PAIR_ASSESSED", 1),
    ("runtime['stats']['retention_enabled'] is (arm == 'retain')",
     "runtime['stats']['retention_enabled'] is True", 1),
    ("runtime['stats']['maximum_live_packed_bytes'] <= 306561024",
     "runtime['stats']['maximum_native_current_layer_bytes'] <= 306561024", 1),
    ("mf['timeout_seconds'] == 360", "mf['timeout_seconds'] == 990", 1),
    ("result['profiled_repetition'] == 1 and result['diagnostic_timing'] is True", "result['profiled_repetition'] is None and result['diagnostic_timing'] is False", 1),
    ("rows[1]['profiled'] is (rank == 2)", "all(row['profiled'] is False for row in rows)", 1),
    ("Profiled complete-update screen is diagnostic.", "Unprofiled one-update pair is a provisional performance screen.", 1),
)
ORIGINAL_PAIR = worker.routed(RAW_PAIR, PAIR_ROUTES, vars(prior))[0]
BINDING_ROUTES = (
    ("    stem = 'sft31-packed-gpu-retention-' + ('operation-' if operation else '') + 'resume-20261008-'",
     "    stem = 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-'\n    require(not operation, 'Fullhot7 SFT reader only')", 1),
    ("+ '_v2'", "+ '_v1'", 1),
    ("'sft31_packed_gpu_retention_'", "'sft31_native_CPU_layout_hot7_six_'", 1),
    ("stem+'preparation-v1.json'", "stem+('preparation-v1.json')", 1),
    ("stem+'admitted-plan-v2.json'", "stem+('admitted-plan-v2.json' if operation else 'admitted-plan-v1.json')", 1),
    ("'manifest-v2.json' if operation else arm+'-manifest-v2.json'", "'manifest-v2.json' if operation else arm+'-manifest-v1.json'", 1),
)
MAIN_ROUTES = (
    ("    stem = 'sft31-packed-gpu-retention-'+args.phase+'-readout-resume-20261008-'",
     "    stem = 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-readout-' if args.phase == 'sft' else 'sft31-packed-gpu-retention-operation-readout-resume-20261008-'", 1),
    ("stem+'admitted-plan-v2.json'", "stem+('admitted-plan-v1.json' if args.phase == 'sft' else 'admitted-plan-v2.json')", 1),
    ("stem+'preparation-v1.json'", "stem+('preparation-v1.json')", 3),
)


def ancestor_contract(value, startup, rank, mode, plan, mf, job, launch):
    expected_source = worker.routed(worker.ORIGINAL_QUEUED, worker.QUEUED_ROUTES, dict(vars(worker.lease)))[1]
    entry = str(Path(worker.__file__).resolve())
    prior.require(startup['rank'] == rank and startup['mode'] == mode
                  and startup['rank_PID'] == value['rank_PID'] and startup['framework_imports'] == startup['GPU_calls'] == 0
                  and startup['entry_sha256'] == value['entry_sha256'] == prior.sha(entry)
                  and startup['original_worker_sha256'] == worker.SOURCE_SHA
                  and startup['lease_helper_sha256'] == worker.LEASE_SHA
                  and startup['plan_sha256'] == value['plan_sha256'] == prior.sha(prior.expected_binding(mode)['admitted_plan']),
                  'Actual pre-Torch rank/mode/source capture')
    prior.require(value['schema'] == 'e2b_queue_ancestor_lease_witness_v1'
                  and value['launch_PID'] == launch['pid'] and value['boot_id'] == launch['boot_id']
                  == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                  and value['job_sha256'] == launch['job_sha256'] == prior.sha(job / 'job.json')
                  and value['launch_sha256'] == prior.sha(job / 'launch.json') and value['source_closure_exact'] is True
                  and value['conflict_probes_blocked'] == 7 and value['duplicate_lease_acquisition'] is False
                  and value['queued_wrapper_source_sha256'] == expected_source
                  and value['ownership_scope'] == 'Seven OFD FLOCKs on exact direct torchrun ancestor; no rank-local inherited FD claim'
                  and value['resource_projection'] == {key:mf[key] for key in ('cpu_threads','worker_threads','max_ram_gib',
                                                       'timeout_seconds','max_gpu_memory_mib')}, 'Actual source-bound queue ancestor witness')
    from gpu_queue import LAB, UUIDS
    wanted = {str(LAB / 'lease.lock'):'READ', **{str(LAB / 'gpu-leases' / (UUIDS[i]+'.lock')):'WRITE' for i in range(6)}}
    records = value['lease_descriptors']
    prior.require(set(records) == set(wanted) and len({record['fd'] for record in records.values()}) == 7
                  and all(type(record['fd']) is int and record['fd'] >= 0 and type(record['inode']) is int
                          and record['inode'] > 0 and record['device'] >= 0 and record['mode'] == wanted[path]
                          and 'FLOCK' in record['lock'].split() and wanted[path] in record['lock'].split()
                          for path,record in records.items()), 'Seven distinct exact LAB shared/UUID exclusive ancestor locks')
    chain = value['ancestry']
    prior.require(2 <= len(chain) <= 32 and len({row['pid'] for row in chain}) == len(chain)
                  and chain[0]['pid'] == value['rank_PID'] and chain[0]['pid'] > 0 and chain[0]['ppid'] == launch['pid']
                  and chain[0]['pgrp'] == chain[0]['session'] == value['rank_PID'] and chain[0]['state'] not in ('Z','X')
                  and chain[1]['pid'] == chain[1]['pgrp'] == chain[1]['session'] == launch['pid']
                  and chain[1]['state'] not in ('Z','X') and chain[1]['start_ticks'] == value['launch_start_ticks']
                  and all(a['ppid'] == b['pid'] for a,b in zip(chain,chain[1:])), 'Actual distinct rank/direct torchrun parent process identities')
    boot_seconds = int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    prior.require(abs(boot_seconds + value['launch_start_ticks']/os.sysconf('SC_CLK_TCK')
                      - datetime.fromisoformat(launch['started_utc']).timestamp()) <= 5, 'Actual launch start ticks/recorded epoch')
    shebang = Path(launch['command'][0]).open().readline().strip()
    prior.require(shebang.startswith('#!') and len(shebang[2:].split()) == 1
                  and value['launch_argv'] == [shebang[2:], *launch['command']]
                  and launch['uuids'] == plan['GPU_UUIDs'] and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
                  and len(launch['cores']) == mf['cpu_threads'] == 24, 'Exact live argv and all-six UUID/CPU launch witness')


def pair(bindings):
    witnesses = {}
    for mode in ('control','retain'):
        prior.require(bindings[mode] == prior.expected_binding(mode), 'Exact new prospective ownership binding')
        plan,mf,job,_ = prior.actual_job(bindings[mode])
        launch = prior.read(job / 'launch.json')
        observed = []
        for rank in range(6):
            startup = prior.read(job / 'worker' / ('lease-startup-rank'+str(rank)+'.json'))
            runtime = prior.read(job / 'worker' / ('packed-retention-rank'+str(rank)+'.json'))
            value = startup['queue_ancestor_lease_witness']
            prior.require(runtime['queue_ancestor_lease_witness'] == value and 'lease_FDs' not in runtime
                          and runtime['source_sha256'] == plan['source_sha256'], 'Same actual startup/runtime ancestor witness and selected source closure')
            ancestor_contract(value,startup,rank,mode,plan,mf,job,launch)
            observed.append(value)
        prior.require(len({x['rank_PID'] for x in observed}) == 6
                      and len({(x['launch_PID'],x['launch_start_ticks'],x['boot_id']) for x in observed}) == 1
                      and all(x['lease_descriptors'] == observed[0]['lease_descriptors'] for x in observed),
                      'Six distinct real ranks share exactly one actual queue owner and seven lock descriptors')
        witnesses[mode] = {'actual_rank_PIDs':[x['rank_PID'] for x in observed],
                           'launch_PID':observed[0]['launch_PID'], 'seven_ancestor_FLOCKs_verified_per_rank':True}
    result = ORIGINAL_PAIR(bindings)
    hot7_actual_contract(result, bindings)
    quality_actual_contract(result, bindings)
    result['all_rank_queue_ancestor_ownership'] = witnesses
    result['rank_local_inherited_lease_FDs_claimed'] = False
    return result


def hot7_actual_contract(result, bindings):
    for arm in ('control', 'retain'):
        plan = prior.read(bindings[arm]['admitted_plan'])
        worker.require_hot_operation(plan)
        for rank in range(6):
            runtime = result['arms'][arm]['ranks'][rank]['runtime']
            stats = runtime['stats']
            prior.require(stats['retention_enabled'] is True
                          and stats['configuration'] == 'hot7'
                          and stats['maximum_native_current_layer_bytes'] <= 306561024,
                          'Actual selected-control or hot7 scope with unchanged current-layer bound')
            prior.require(stats['configuration']=='hot7' and stats['hot_layers']==list(range(53,60)) and stats['hot_byte_cap']==1960132608
                and stats['actual_preparation_misses']==3164 and stats['cross_layer_hits']==168 and stats['logical_H2D_input_bytes']==217779093504
                and stats['maximum_held_bytes']==stats['maximum_union_packed_bytes']==1960132608 and stats['maximum_extra_vs_current_layer_bytes']==1653571584
                and stats['explicit_update_clears']==7 and stats['passed_backward_layer_releases']==413 and stats['held_empty'] is stats['versions_unchanged'] is True,
                'Same actual selected hot7 GPU lifetime/immutable ledger in both arms')
            prior.require(stats['common_native_quality_cache_events'] == [{'completed_training_traversals':n,'original_native_cache_methods_for_scoring':True,'all_caches_empty_after_scoring':True,'training_cache_methods_restored':True,'evaluation_not_in_training_cache_counters':True} for n in (1,7)], 'Both original scoring boundaries separate from exact training ledgers')
            expected_initial = plan['initial_NLL_reference']
            prior.require(stats['initial_NLL_reference'] == {'reference_quality':expected_initial['actual_reference_metadata']['quality'],
                'actual_initial_adapter_SHA256':expected_initial['initial_adapter_SHA256_per_rank'][rank],
                'original_empty_Adam_and_gradients':True,'state_and_RNG_unchanged':True,'physical_records':8,
                'original_initial_NLL_forward_calls_this_job':0,'represented_initial_state_and_evaluation_source_contract':expected_initial['source_identity_proof']},
                'Actual rank represented initial state, original unchanged state/RNG and exact inherited initial records')
            mapped=stats['mapped_CPU_input_layouts']
            if arm=='control':
                prior.require(stats['CPU_input_storage']=='original_native_layout' and mapped is None,'Actual original copied CPU layout control')
            else:
                prior.require(stats['CPU_input_storage']=='mapped_native_layout' and mapped['methods_restored'] is mapped['CPU_cache_empty']
                    is mapped['all_mapping_owners_released'] is mapped['versions_unchanged'] is mapped['current_layer_scope'] is True
                    and mapped['maximum_mapped_payload_bytes']<=306561024 and mapped['maximum_CPU_cache_bytes']<=306561024
                    and mapped['mapping_opens']==786 and mapped['mapping_layer_releases']==786 and mapped['mapping_hits']==20
                    and mapped['unreleased_mapping_paths']==[], 'Actual full original traversal one-layer mapped owner/lifetime/stat/immutable guards')
            worker.require_layout_data_gate(plan)
    result['hot7_all_rank_cache_ledger_verified'] = True
    result['admission_metadata_transition'] = {'default_off': [True, False], 'all_other_non_source_fields_unchanged': True}
    result['qualification'] = 'Original six-changing-update pilot; native arithmetic unchanged; original heldout criterion applied separately from exact diagnostics'



def quality_actual_contract(result, bindings):
    import analyze_sft_quality_pair_v2 as stats
    quality, items, protocols, exports = {}, {}, {}, {}
    for arm in ('control','retain'):
        binding = bindings[arm]
        plan, mf, job, receipt = prior.actual_job(binding)
        policy = plan['original_quality_policy']
        prior.require(policy['margin_nats_per_token']==.01 and policy['paired_repository_bootstrap']['draws']==10000
            and policy['paired_repository_bootstrap']['seed']==7 and policy['paired_repository_bootstrap']['one_sided_upper_quantile']==.95,
            'Original declared heldout margin and clustered bootstrap')
        q = prior.read(job/'worker/quality.json')
        prior.require(set(q)=={'initial','update6'} and all(v['inputs_sha256']==policy['fixture_sha256'] for v in q.values()), 'Exact original initial/final heldout fixture')
        inherited = prior.read(plan['initial_NLL_reference']['actual_reference_metadata']['quality']['path'])['initial']
        prior.require(q['initial']['score']==inherited['score'] and all(a['records']==b['records']
            for a,b in zip(q['initial']['per_rank'],inherited['per_rank'])), 'Exactly inherited original initial NLL records/aggregate; current timing measured separately')
        stats.verify_quality(q)
        item = {'path':job,'job':mf,'launch':prior.read(job/'launch.json'),'receipt':receipt,'result':result['arms'][arm]['result'],'quality':q}
        actual = [value.replace('{output}',str(job/'worker')) for value in plan['worker_arguments']]
        executed = {**item,'job':{**mf,'command':actual}}
        protocols[arm] = stats.derive_protocol(executed)
        exports[arm] = stats.verify_export(item)
        quality[arm], items[arm] = q, item
    prior.require(protocols['control']==protocols['retain'], 'Same source-derived original changing masks and continuous Adam schedule')
    a,b = (quality[arm]['update6']['score'] for arm in ('control','retain'))
    bound = stats.bootstrap(a['per_repo'], b['per_repo'], samples=10000, seed=7)
    delta = b['nll']-a['nll']
    point, upper = delta<=.01, bound['upper95_nats_per_token']<=.01
    status = 'PILOT_NLL_NONINFERIORITY_SUPPORTED' if point and upper else 'PILOT_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN' if not point else 'PILOT_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE'
    loops = [result['arms'][arm]['result']['measured_loop'] for arm in ('control','retain')]
    result['original_heldout_pilot'] = {'status':status,'margin_nats_per_token':.01,'final_delta_nats_per_token':delta,
        'repo_bootstrap':bound,'point_within_margin':point,'one_sided_upper95_within_margin':upper,
        'initial_NLL':[quality[arm]['initial']['score']['nll'] for arm in ('control','retain')],
        'final_NLL':[a['nll'],b['nll']],'protocol':protocols['control'],'export_state_metadata':exports,
        'first_observed_equivalent_quality':stats.observed_target(quality['control']['initial']['score']['nll'],a['nll'],b['nll'],.01,*loops,candidate_initial=quality['retain']['initial']['score']['nll']),
        'stages':{arm:stats.stage_energy(items[arm]['result'],quality[arm]) for arm in ('control','retain')},
        'quality_file_SHA256':{arm:prior.sha(items[arm]['path']/'worker/quality.json') for arm in ('control','retain')},
        'scope':'One training seed/six updates/44 examples/23 repositories; bootstrap is heldout sampling uncertainty; no convergence or repair qualification'}
    result['quality_qualified'] = point and upper
    result['automatic_promotion'] = False
    result['limits'] = 'Fresh exclusive six-update timing pair and original pilot heldout criterion; exact gradients/weights/loss hashes remain diagnostics. Whole worker/setup/export/score and measured-loop scopes remain separate.'


def prepared():
    prior.require(prior.sha(SOURCE) == SOURCE_SHA, 'Original full-state/cache readout changed')
    namespace = vars(prior)
    prior.expected_binding = worker.routed(ORIGINAL_BINDING, BINDING_ROUTES, namespace)[0]
    prior.main = worker.routed(ORIGINAL_MAIN, MAIN_ROUTES, namespace)[0]
    prior.pair = pair
    prior.__file__ = str(Path(__file__).resolve())
    return prior


if __name__ == '__main__':
    prepared().main()
