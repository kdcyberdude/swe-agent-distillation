"""Default-off exact-state six-update forward-only SM120 softmax pilot readout."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_single_mlp_cache_readout_resume_20261008 as selected

exact,joint,stats,quality=selected.exact,selected.joint,selected.stats,selected.quality
HERE,ROOT,require=selected.HERE,selected.ROOT,selected.require
ENTRY=str(HERE/'e2b_softmax_resource_sft_resume_20261008.py')
ENTRY_SHA='b3f797a9e6af3696e5bdc58357b5bd831268b94ac511e2f693770078cb2961c3'
ARMS=('native','forward_interleave')
PREP=HERE/'e2b-softmax-resource-sft-readout-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'e2b-softmax-resource-sft-readout-resume-20261008-admitted-plan-v2.json'


def pin(value):return quality.pinned(value['path'],value['sha256'])


def primitive(value,plan):
    require(value['schema']=='e2b_softmax_resource_readout_v1'
        and value['status']=='ONE_RETAINED_SM120_ROW_SCHEDULING_DIAGNOSTIC_ADMITTED'
        and value['native_library']==plan['native_library'] and value['candidate_library']==plan['candidate_library']
        and set(value['numerical'])=={'FW','BW'},'Exact earned softmax libraries/operation scope required')
    for item in value['numerical'].values():
        require(item['full_elements']==442352768 and item['full_BF16_bytes_exact'] is True
            and item['mismatched_raw_BF16_elements']==0 and item['native_finite'] is True and item['candidate_finite'] is True
            and item['selected_native_equals_expected_bytes'] is True and item['selected_candidate_equals_expected_bytes'] is True,
            'Original full primitive byte/finite and selected-row gates required')


def softmax_witnesses(values,arm,plan,digest):
    require([v['rank'] for v in values]==list(range(6)),'All six actual softmax witnesses required')
    for rank,v in enumerate(values):
        active=arm=='forward_interleave' and rank in (0,1,5)
        require(v['schema']=='e2b_softmax_forward_schedule_SFT_runtime_v1' and v['softmax_arm']==arm
            and v['completed'] is True and v['candidate_active'] is active and v['plan_sha256']==digest
            and v['entry_sha256']==ENTRY_SHA and v['capability']==([12,0] if rank in (0,1,5) else [8,9])
            and v['original_extension_restored'] is True and v['original_selected_norm_delegations']==1
            and v['original_SFT_source_forks']==0 and v['backward_arithmetic_native'] is True
            and v['cached_forward_arithmetic_native'] is True and v['automatic_promotion'] is False,
            'Forward-only architecture/restore/source/runtime contract differs')
        actual=v['actual_native_library']
        require(set(actual)=={'path','sha256'} and Path(actual['path']).is_absolute()
            and Path(actual['path']).suffix=='.so' and actual['sha256']==plan['native_library']['sha256']
            and stats.sha(Path(actual['path']))==actual['sha256'],'Actual loaded native SO differs on a rank')
        if active:
            require(set(v['calls'])=={'forward_recompute'} and type(v['calls']['forward_recompute']) is int
                and 35*7<=v['calls']['forward_recompute']<=35*14,
                'Seven original passes and at most one checkpoint replay per layer must dispatch candidate')
        else:require(v['calls']=={},'Native/SM89 arm must keep original forward and backward')


def admit(item,arm,prespec):
    joint.validate_receipt(item)
    require(str(item['path'])==prespec['jobs'][arm],'Wrong prospective softmax job')
    manifest=pin(prespec['manifests'][arm]);require(item['job']==manifest,'Actual full manifest differs')
    for digest in set(item['job']['source_sha256'].values()):
        require(stats.sha(item['path']/'sources'/digest)==digest,'Executed source archive changed')
    path=prespec['admitted_plans'][arm]
    require(item['job']['command']==[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
        ENTRY,'--run','--plan',path,'--softmax-arm',arm,'--output','{output}'],'Exact original launcher/arm differs')
    plan,digest=joint.archived(item,path);prepared=pin(prespec['preparations'][arm])
    require(digest==prespec['admitted_plan_sha256'][arm] and plan['dispatch_admitted'] is True
        and plan['default_off'] is False and plan['hold_reason'] is None,'Explicit root GPU admission required')
    for key,value in prepared.items():
        if key not in ('dispatch_admitted','default_off','hold_reason','source_sha256'):
            require(plan[key]==value,'Protected forward-only SFT preparation changed: '+key)
    require(set(plan)-set(prepared)=={'root_source_admission'}
        and plan['root_source_admission']==prespec['root_source_admission'][arm],'Exact root source metadata required')
    review,review_sha=joint.archived(item,plan['root_source_admission']['path'])
    require(review_sha==plan['root_source_admission']['sha256'] and review==prespec['root_source_review_contract'][arm],
        'Actual archived root source admission differs')
    wanted={**prepared['source_sha256'],prespec['preparations'][arm]['path']:prespec['preparations'][arm]['sha256'],
        plan['root_source_admission']['path']:plan['root_source_admission']['sha256'],**prespec['extra_predeclared_source_pins']}
    require(plan['source_sha256']==wanted and item['job']['source_sha256']=={**wanted,path:digest},
        'Exact root source superset/actual plan archive required')
    for library in ('native_library','candidate_library'):
        require(plan['source_sha256'].get(plan[library]['path'])==plan[library]['sha256'],
            'Both compiled SOs must be inside executed source closure')
    operation,operation_sha=joint.archived(item,plan['operation_readout']['path'])
    require(operation_sha==plan['operation_readout']['sha256']==prespec['operation_readout']['sha256'],
        'Original independent primitive readout changed');primitive(operation,plan)
    for key,value in prepared['resources'].items():require(item['job'][key]==value,'Original resource cap differs: '+key)
    require(item['job']['kind']=='performance' and item['job']['environment']=={} and item['quality'] is None
        and 'heldout_quality' not in item['result'] and plan['norm_arm']=='fused' and plan['softmax_arm']==arm
        and item['launch']['uuids']==plan['uuids'],'Original no-heldout selected Norm composition required')
    expected,rows,layers=joint.verify_training(item,plan)
    require('--quality-inputs' not in plan['sft_arguments'],'No repeated quality calls allowed')
    runtime=selected.selected_runtime(item,plan,digest,rows,layers)
    softmax=[stats.read(item['path']/f'worker/softmax-forward-runtime-rank{r}.json') for r in range(6)]
    softmax_witnesses(softmax,arm,plan,digest);runtime['softmax']=softmax
    return plan,expected,runtime


def exact_states(reference,item,expected):
    value=joint.verify_states(reference,item,expected)
    require(value['full_adapters']['bytes_equal'] is True and len(value['ranks'])==6
        and all(v['training_state']['bytes_equal'] is True and v['final_gradients']['bytes_equal'] is True
            and v['finite'] is True and v['parameter_count']==100 and v['Adam_step']==6 for v in value['ranks']),
        'Every adapter, every-rank400Adam tensor and100UPDATE1gradient payload must be byte exact')
    return value


def timeline(item,prepared):
    launched=datetime.fromisoformat(item['launch']['started_utc']);finished=datetime.fromisoformat(item['receipt']['finished_utc'])
    prepared_utc=datetime.fromisoformat(prepared['created_utc']);require(prepared_utc<=launched<=finished,'Preparation/launch/closure order differs')
    return dict(prepared_utc=prepared['created_utc'],launch_started_utc=item['launch']['started_utc'],
        receipt_finished_utc=item['receipt']['finished_utc'],prepared_to_launch_seconds=(launched-prepared_utc).total_seconds(),
        launch_to_receipt_seconds=(finished-launched).total_seconds(),queue_worker_wall_seconds=item['receipt']['wall_seconds'],
        queue_enqueue_timestamp=None,setup_warmup_export_seconds_not_in_measured_loop=item['receipt']['wall_seconds']-item['result']['measured_loop']['seconds'],
        scope='Source preparation-to-launch includes review, other leased diagnostics and scheduling; it is not a queue-wait-only metric. Enqueue time is not retained in job.json. Whole worker timing includes setup/warmup/export, raw training loop is separate.')


def analyze(prespec):
    qualified=pin(prespec['selected_norm_admission'])
    require(qualified['schema']=='e2b_fused_norm_SFT_pilot_readout_v1'
        and qualified['norm_training_quality_pilot_supported'] is True and qualified['automatic_promotion'] is False,
        'Retained selected Norm6 state/quality admission required')
    reference=stats.load_job(Path(prespec['reference_job']))
    for name in ('job.json','launch.json','receipt.json','worker/result.json'):
        p=reference['path']/name;require(stats.sha(p)==qualified['evidence_sha256'][str(p)],'Selected Norm reference changed')
    pairs,plans,states,runtimes={}, {}, {}, {}
    for arm in ARMS:
        pairs[arm]=stats.load_job(Path(prespec['jobs'][arm]));plans[arm],expected,runtimes[arm]=admit(pairs[arm],arm,prespec)
        comparator=reference if arm=='native' else pairs['native']
        exact.exact_trajectory(comparator,pairs[arm],'native');states[arm]=exact_states(comparator,pairs[arm],expected)
    a,b=[pairs[arm] for arm in ARMS];joint.compare_identity(a,b)
    require(joint.training_argv(plans[ARMS[0]]['sft_arguments'])==joint.training_argv(plans[ARMS[1]]['sft_arguments']),
        'Original matched training argv differs')
    for key in ('gpus','cpu_threads','worker_threads','max_ram_gib','max_gpu_memory_mib','environment','timeout_seconds','kind','diagnostic_timing','decision'):
        require(a['job'][key]==b['job'][key],'Controlled resources differ: '+key)
    for key in ('boot_id','loaded_driver','uuids','environment','cores'):
        require(a['launch'][key]==b['launch'][key],'Actual controlled launch environment differs: '+key)
    require(datetime.fromisoformat(a['receipt']['finished_utc'])<=datetime.fromisoformat(b['launch']['started_utc'])
        and sum(x['receipt']['wall_seconds'] for x in pairs.values())<=180,'Arms overlap or pair exceeds180s')
    loops=[v['result']['measured_loop'] for v in (a,b)]
    return dict(schema='e2b_softmax_forward_schedule_exact_SFT_readout_v1',status='EXACT_REFERENCE_CONTROL_CANDIDATE_TRAJECTORY_AND_FULL_STATES_VERIFIED',
        created_utc=datetime.now(timezone.utc).isoformat(),all42_loss_full100_gradient_hash_rows_exact=True,
        all100_adapter_and_all6rank400Adam_and100UPDATE1gradient_payloads_bytes_exact=True,exact_states=states,runtime_witnesses=runtimes,
        original_backward_and_cached_forward_native=True,quality_reuse=dict(eligible=True,new_heldout_calls=0,
            selected_norm_admission_sha256=prespec['selected_norm_admission']['sha256'],
            pooled66=qualified['quality']['populations']['expanded66'],fresh22_diagnostic=qualified['quality']['populations']['fresh22'],
            scope='Exact original Norm6 final adapter/state only. No new48update quality or convergence qualification.'),
        performance=dict(native=loops[0],forward_interleave=loops[1],throughput_change_pct=100*(loops[1]['input_tokens_per_second']/loops[0]['input_tokens_per_second']-1),
            time_change_pct=100*(loops[1]['seconds']/loops[0]['seconds']-1),energy_change_pct=100*(loops[1]['joules']/loops[0]['joules']-1),
            positive_throughput_gain=loops[1]['seconds']<loops[0]['seconds'],
            scope='Original raw max-rank six-update covering time and sum of six raw NVML board energies, independently recomputed by original joint.verify_training.'),
        timeline={arm:timeline(pairs[arm],pin(prespec['preparations'][arm])) for arm in ARMS},
        useful_training_FLOPs=2530043430322176,automatic_promotion=False,training_best_selected=False,physical_limit_proven=False,
        original_strict_compact_numerical_qualified=False,original_compact_old44_quality='INCONCLUSIVE_UNCHANGED',
        final_update6_gradient_arrays_retained=False,whole_GRPO_cycle_qualified=False,DRAM_bytes_measured=False,PCIe_bytes_measured=False,
        evidence_sha256={str(p):stats.sha(p) for x in pairs.values() for p in [x['path']/n for n in ('job.json','launch.json','receipt.json','worker/result.json')]},
        limits=['442352768-element primitive equality is one retained SM120 case; affected fullwidth training states provide this pilot regression.',
            'Primitive forward4.24pct and no backward gain are operation diagnostics; no end-to-end gain is inferred.',
            'All42 preclip100parameter hashes include update6; retained gradient arrays are update1, not update6.',
            'Finite exact one-seed six-update state supports prior quality reuse; longer time-to-equivalent-quality and physics closure remain open.',
            'Inherited stable-backward quality prose is historical. Any candidate state mismatch rejects this exact-arithmetic pilot.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"payload_reads":0,"framework_imports":0}');return
    require(args.plan.resolve()==ADMITTED and args.output.resolve().parent==HERE and not args.output.exists(),'Root admitted plan and fresh research output required')
    prespec=stats.read(args.plan);prepared=stats.read(PREP)
    require(prespec['dispatch_admitted'] is True and prespec['default_off'] is False,'Explicit CPU admission required')
    for key,value in prepared.items():
        if key not in ('dispatch_admitted','default_off','manifests','admitted_plan_sha256','root_source_admission','root_source_review_contract','extra_predeclared_source_pins'):
            require(prespec[key]==value,'Protected CPU preparation changed: '+key)
    require(set(prespec)==set(prepared) and prespec['reader_sha256']==stats.sha(Path(__file__)),'Exact CPU reader/field set required')
    for path,digest in prespec['source_sha256'].items():require(stats.sha(Path(path))==digest,'Frozen CPU source changed')
    os.environ['CUDA_VISIBLE_DEVICES']='';os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('110s softmax SFT CPU readout exceeded')));signal.setitimer(signal.ITIMER_REAL,110)
    value=analyze(prespec);require('torch' not in sys.modules and 'numpy' not in sys.modules,'Framework entered stdlib readout')
    value['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,framework_imports=0)
    require(value['CPU_resources']['wall_seconds']<=110 and value['CPU_resources']['peak_RSS_bytes']<=2*2**30,'CPU resource bound exceeded')
    value['readout_plan_sha256']=stats.sha(args.plan)
    with args.output.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=value['status'],performance=value['performance'],CPU_resources=value['CPU_resources'])))


if __name__=='__main__':main()
