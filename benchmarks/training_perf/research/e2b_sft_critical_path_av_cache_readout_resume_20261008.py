"""Default-off exact-state and controlled-loop readout of SM120 AV checkpoint caching."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_softmax_resource_sft_readout_resume_20261008 as previous
import e2b_sft_critical_path_av_cache_config_resume_20261008 as cache

exact,joint,stats,quality=previous.exact,previous.joint,previous.stats,previous.quality
HERE,ROOT,require=previous.HERE,previous.ROOT,previous.require
ENTRY=str(HERE/'e2b_sft_critical_path_av_cache_resume_20261008.py')
ENTRY_SHA='8615a4d31f5c4da7d97b1df8a1a09a10d24ff80fbe9fa29d7d9de945e796b5a2'
ARMS=('native','av')
PREP=HERE/'e2b-sft-critical-path-av-cache-readout-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'e2b-sft-critical-path-av-cache-readout-resume-20261008-admitted-plan-v2.json'


def pin(value):return quality.pinned(value['path'],value['sha256'])


def cache_witnesses(item,arm,plan,digest,values,config):
    require([v['rank'] for v in values]==list(range(6)),'All six actual SAC-cache runtime witnesses required')
    source_sha=item['job']['source_sha256'][plan['cache_source']]
    source=(item['path']/'sources'/source_sha).read_bytes()
    require(hashlib.sha256(source).hexdigest()==source_sha,'Original archived SAC source changed')
    fork_sha=hashlib.sha256(cache.fork_source(source.decode()).encode()).hexdigest()
    layer_types=config['text_config']['layer_types']
    require(len(layer_types)==35 and layer_types.count('sliding_attention')==28,'Original attention layer geometry required')
    summaries=[]
    for rank,(v,report) in enumerate(zip(values,item['result']['per_rank'])):
        active=arm=='av' and rank in (0,1,5);metadata=report['checkpoint_cache']
        require(v['schema']=='e2b_sft_attention_av_cache_runtime_v1' and v['rank']==rank and v['cache_arm']==arm
            and v['completed'] is True and v['candidate_active'] is active and v['configure_calls']==1
            and v['capability']==([12,0] if rank in (0,1,5) else [8,9]) and v['UUID']==plan['uuids'][rank]
            and v['plan_sha256']==digest and v['entry_sha256']==ENTRY_SHA and v['original_configure_restored'] is True
            and v['original_SFT_source_forks']==0 and v['original_SAC_source_sha256']==source_sha
            and v['executed_SAC_source_fork_sha256']==(fork_sha if active else None)
            and v['NCCL_closed'] is True and v['cast_or_clone_added'] is False and v['automatic_promotion'] is False,
            'Cache architecture/source/call/restore/closure witness differs')
        cap=(30 if rank in (0,1,5) else 23)*2**30
        require(type(v['peak_allocated_GPU_bytes']) is int and 0<v['peak_allocated_GPU_bytes']<=v['peak_reserved_GPU_bytes']<=cap
            and 0<v['wall_seconds']<=90,'Original positive allocator/lifetime cap differs')
        projections={str(i):['gate_proj','up_proj','down_proj'] if rank in (0,1,5) or i<15 or i%2==0 else ['down_proj'] for i in range(35)}
        require(metadata['mode']=='mlp_window_capacity' and metadata['layer_indices']==list(range(35))
            and metadata['projections']==projections and (metadata['device_capacity_bytes']>28*2**30)==(rank in (0,1,5)),
            'Original MLP cache selector/capacity must remain unchanged')
        total=dict(saved_calls=0,reused_calls=0,saved_output_bytes=0,avoided_matrix_flops=0)
        av_total=dict(saved_calls=0,reused_calls=0,saved_output_bytes=0,avoided_matrix_flops=0);records=[];per_pass_bytes=[]
        for row in report['rows']:
            tokens=row['input_tokens'];require(7169<=tokens<=8192,'Original AV source length range required')
            require(type(row['peak_allocated_bytes']) is int and 0<row['peak_allocated_bytes']<=row['peak_reserved_bytes']<=cap,
                'Each original pass must remain within its allocator cap')
            widths=[(6144 if i<15 else 12288) if name!='down_proj' else 1536 for i,names in enumerate(projections.values()) for name in names]
            flops=sum(2*tokens*1536*(6144 if i<15 else 12288) for i,names in enumerate(projections.values()) for _ in names)
            expected=dict(saved_calls=len(widths),reused_calls=len(widths),saved_output_bytes=2*tokens*sum(widths),avoided_matrix_flops=flops)
            require(row['checkpoint_cache_observation']==expected,'Original MLP cache counts/bytes/work changed')
            for key,value in expected.items():total[key]+=value
            if active:
                per_pass_bytes.append(8*tokens*(28*256+7*512)*2)
                for kind in layer_types:
                    width=256 if kind=='sliding_attention' else 512
                    records.append(dict(ordinal=len(records),tokens=tokens,width=width,probability_shape=[8,tokens,tokens],
                        probability_stride=[tokens*tokens,tokens,1],value_shape=[8,tokens,width],value_stride=[0,width,1],
                        output_shape=[8,tokens,width],output_stride=[tokens*width,width,1],dtype='torch.bfloat16',
                        output_bytes=8*tokens*width*2,is_recompute=False))
                av_total['saved_calls']+=35;av_total['reused_calls']+=35
                av_total['saved_output_bytes']+=per_pass_bytes[-1];av_total['avoided_matrix_flops']+=2*8*tokens*tokens*(28*256+7*512)
        require(metadata['counts']==total,'Whole original seven-pass MLP cache counters changed')
        av=metadata.get('attention_av_cache')
        require(v['attention_av_cache']==av,'Actual source metadata and runtime AV witnesses differ')
        if active:
            require(av==dict(counts=av_total,records=records,
                scope='Only original BF16 attention AV bmm outputs; original MLP selectors/counts unchanged',
                output_dtype='torch.bfloat16',cast_or_clone_added=False) and len(records)==245,
                'Original seven-pass/35-layer represented AV output geometry/count/byte/work records differ')
        else:require(av is None,'Native or SM89 rank must retain original SAC policy')
        summaries.append(dict(rank=rank,candidate_active=active,original_MLP_counts=total,AV_counts=av_total,
            AV_cached_bytes_per_pass=per_pass_bytes,maximum_per_pass_AV_bytes=max(per_pass_bytes,default=0),
            peak_allocated_GPU_bytes=max(v['peak_allocated_GPU_bytes'],max(row['peak_allocated_bytes'] for row in report['rows'])),
            peak_reserved_GPU_bytes=max(v['peak_reserved_GPU_bytes'],max(row['peak_reserved_bytes'] for row in report['rows'])),
            runtime_allocator_scope='Original SFT resets allocator peak each pass; whole seven-pass maximum recomputed from all row peaks plus post-export runtime peak.'))
    return summaries


def admit(item,arm,prespec):
    joint.validate_receipt(item)
    require(str(item['path'])==prespec['jobs'][arm],'Wrong prospective attention-cache job')
    manifest=pin(prespec['manifests'][arm]);require(item['job']==manifest,'Actual full queued manifest differs')
    for digest in set(item['job']['source_sha256'].values()):require(stats.sha(item['path']/'sources'/digest)==digest,'Executed source archive changed')
    path=prespec['admitted_plans'][arm]
    require(item['job']['command']==[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
        ENTRY,'--run','--plan',path,'--cache-arm',arm,'--output','{output}'],'Exact original launcher/cache arm differs')
    plan,digest=joint.archived(item,path);prepared=pin(prespec['preparations'][arm])
    require(digest==prespec['admitted_plan_sha256'][arm],'Actual admitted GPU plan digest differs')
    from e2b_sft_critical_path_av_cache_resume_20261008 import plan_contract
    plan_contract(prepared,plan)
    require(plan['root_source_admission']==prespec['root_source_admission'][arm],'Exact root source metadata differs')
    review,review_sha=joint.archived(item,plan['root_source_admission']['path'])
    require(review_sha==plan['root_source_admission']['sha256'] and review==prespec['root_source_review_contract'][arm],
        'Archived root source admission differs')
    wanted={**prepared['source_sha256'],prespec['preparations'][arm]['path']:prespec['preparations'][arm]['sha256'],
        plan['root_source_admission']['path']:plan['root_source_admission']['sha256'],**prespec['extra_predeclared_source_pins']}
    require(plan['source_sha256']==wanted and item['job']['source_sha256']=={**wanted,path:digest},'Exact source closure/actual plan archive differs')
    for key,value in prepared['resources'].items():require(item['job'][key]==value,'Original controlled resource cap differs: '+key)
    require(item['job']['kind']=='performance' and item['job']['environment']=={} and item['job']['diagnostic_timing'] is False
        and item['quality'] is None and 'heldout_quality' not in item['result'] and plan['cache_arm']==arm
        and plan['norm_arm']=='fused' and plan['softmax_arm']=='forward_interleave' and item['launch']['uuids']==plan['uuids'],
        'Original selected/no-heldout training scope differs')
    operation,op_sha=joint.archived(item,plan['operation_readout']['path'])
    require(op_sha==plan['operation_readout']['sha256'],'Earned softmax operation admission changed');previous.primitive(operation,plan)
    expected,rows,layers=joint.verify_training(item,plan)
    require('--quality-inputs' not in plan['sft_arguments'],'No duplicate quality scoring permitted')
    runtime=previous.selected.selected_runtime(item,plan,digest,rows,layers)
    softmax=[stats.read(item['path']/f'worker/softmax-forward-runtime-rank{r}.json') for r in range(6)]
    previous.softmax_witnesses(softmax,'forward_interleave',plan,digest);runtime['softmax']=softmax
    values=[stats.read(item['path']/f'worker/attention-av-cache-runtime-rank{r}.json') for r in range(6)]
    config,_=joint.archived(item,str(ROOT/'models/gemma-4-E2B-it/config.json'))
    runtime['attention_AV']=cache_witnesses(item,arm,plan,digest,values,config)
    return plan,expected,runtime


def analyze(prespec):
    qualified=pin(prespec['current_control_admission']);prior=pin(prespec['selected_norm_admission'])
    require(qualified['schema']=='e2b_softmax_forward_schedule_exact_SFT_readout_v1'
        and qualified['all42_loss_full100_gradient_hash_rows_exact'] is True
        and qualified['all100_adapter_and_all6rank400Adam_and100UPDATE1gradient_payloads_bytes_exact'] is True
        and qualified['quality_reuse']['eligible'] is True and qualified['automatic_promotion'] is False
        and prior['norm_training_quality_pilot_supported'] is True and prior['automatic_promotion'] is False,
        'Pinned current selected source/state and original Norm6 quality admission required')
    reference=stats.load_job(Path(prespec['reference_job']))
    for name in ('job.json','launch.json','receipt.json','worker/result.json'):
        p=reference['path']/name;require(stats.sha(p)==qualified['evidence_sha256'][str(p)],'Current selected reference changed')
    pairs,plans,states,runtimes={}, {}, {}, {}
    for arm in ARMS:
        pairs[arm]=stats.load_job(Path(prespec['jobs'][arm]));plans[arm],expected,runtimes[arm]=admit(pairs[arm],arm,prespec)
        comparator=reference if arm=='native' else pairs['native']
        exact.exact_trajectory(comparator,pairs[arm],'native');states[arm]=previous.exact_states(comparator,pairs[arm],expected)
    a,b=[pairs[arm] for arm in ARMS];joint.compare_identity(a,b)
    require(joint.training_argv(plans['native']['sft_arguments'])==joint.training_argv(plans['av']['sft_arguments']), 'Matched original training argv differs')
    for key in ('gpus','cpu_threads','worker_threads','max_ram_gib','max_gpu_memory_mib','environment','timeout_seconds','kind','diagnostic_timing','decision'):
        require(a['job'][key]==b['job'][key],'Controlled resources differ: '+key)
    for key in ('boot_id','loaded_driver','uuids','environment','cores'):
        require(a['launch'][key]==b['launch'][key],'Actual controlled launch environment differs: '+key)
    require(datetime.fromisoformat(a['receipt']['finished_utc'])<=datetime.fromisoformat(b['launch']['started_utc'])
        and sum(x['receipt']['wall_seconds'] for x in pairs.values())<=180,'Arms overlap or pair exceeds180s')
    memory=[]
    for rank,(native,candidate) in enumerate(zip(runtimes['native']['attention_AV'],runtimes['av']['attention_AV'])):
        growth=candidate['peak_reserved_GPU_bytes']-native['peak_reserved_GPU_bytes']
        limit=plans['av']['cache_configuration']['extra_peak_reserved_over_control_byte_limit']
        if rank in (0,1,5):require(growth<=limit,'Added AV cache memory exceeds predeclared output/allocator allowance')
        memory.append(dict(rank=rank,peak_reserved_growth_bytes=growth,extra_memory_limit_bytes=limit if rank in (0,1,5) else None,
            maximum_per_pass_AV_bytes=candidate['maximum_per_pass_AV_bytes']))
    loops=[v['result']['measured_loop'] for v in (a,b)]
    return dict(schema='e2b_attention_AV_cache_exact_SFT_readout_v1',status='EXACT_REFERENCE_CONTROL_CANDIDATE_TRAJECTORY_AND_FULL_STATES_VERIFIED',
        created_utc=datetime.now(timezone.utc).isoformat(),all42_loss_full100_gradient_hash_rows_exact=True,
        all100_adapter_all6rank400Adam_and100UPDATE1gradient_payloads_bytes_exact=True,exact_states=states,runtime_witnesses=runtimes,memory=memory,
        quality_reuse=dict(eligible=True,new_heldout_calls=0,selected_norm_admission_sha256=prespec['selected_norm_admission']['sha256'],
            pooled66=prior['quality']['populations']['expanded66'],fresh22_diagnostic=prior['quality']['populations']['fresh22'],
            scope='Exact original Norm6 final adapter/state only; no new48update state or convergence qualification.'),
        performance=dict(native=loops[0],AV_cache=loops[1],throughput_change_pct=100*(loops[1]['input_tokens_per_second']/loops[0]['input_tokens_per_second']-1),
            time_change_pct=100*(loops[1]['seconds']/loops[0]['seconds']-1),energy_change_pct=100*(loops[1]['joules']/loops[0]['joules']-1),
            positive_throughput_gain=loops[1]['seconds']<loops[0]['seconds'],
            scope='Raw six-rank max loop interval and summed six-board NVML energy, independently recomputed by unchanged joint.verify_training.'),
        timeline={arm:previous.timeline(pairs[arm],pin(prespec['preparations'][arm])) for arm in ARMS},
        useful_training_FLOPs=2530043430322176,avoided_AV_replay_FLOPs_separate_from_useful_denominator=[v['AV_counts']['avoided_matrix_flops'] for v in runtimes['av']['attention_AV']],
        automatic_promotion=False,training_best_selected=False,physical_limit_proven=False,DRAM_bytes_measured=False,PCIe_bytes_measured=False,
        original_strict_compact_numerical_qualified=False,original_compact_old44_quality='INCONCLUSIVE_UNCHANGED',
        final_update6_gradient_arrays_retained=False,whole_GRPO_cycle_qualified=False,
        evidence_sha256={str(p):stats.sha(p) for x in pairs.values() for p in [x['path']/n for n in ('job.json','launch.json','receipt.json','worker/result.json')]},
        limits=['Rank1 replay87.788ms is a profiled local upper diagnostic, not an expected six-rank gain.',
            'All42 preclip100parameter hashes include update6; retained gradient arrays are update1.',
            'Cache MUST_SAVE stores original BF16 output. Recompute work deletion has no effect on useful-training FLOP denominator.',
            'Any resource/replay/source/nonfinite/state mismatch rejects the pilot before quality reuse.',
            'Prior strict compact and old44 quality limitations remain unchanged; no time-to-equivalent-quality or physics closure.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"payload_reads":0,"framework_imports":0}');return
    require(args.plan.resolve()==ADMITTED and args.output.resolve().parent==HERE and not args.output.exists(),'Exact root CPU plan and new output required')
    prespec=stats.read(args.plan);prepared=stats.read(PREP)
    require(prespec['dispatch_admitted'] is True and prespec['default_off'] is False,'Explicit CPU admission required')
    mutable=('dispatch_admitted','default_off','manifests','admitted_plan_sha256','root_source_admission','root_source_review_contract','extra_predeclared_source_pins')
    for key,value in prepared.items():
        if key not in mutable:require(prespec[key]==value,'Protected CPU preparation changed: '+key)
    require(set(prespec)==set(prepared) and prespec['reader_sha256']==stats.sha(Path(__file__)),'Exact CPU field set/reader required')
    for path,digest in prespec['source_sha256'].items():require(stats.sha(Path(path))==digest,'Frozen CPU source changed: '+path)
    os.environ['CUDA_VISIBLE_DEVICES']='';os.sched_setaffinity(0,{47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('110s AV cache CPU readout exceeded')));signal.setitimer(signal.ITIMER_REAL,110)
    value=analyze(prespec);require('torch' not in sys.modules and 'numpy' not in sys.modules,'Framework entered stdlib readout')
    value['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,framework_imports=0)
    require(value['CPU_resources']['wall_seconds']<=110 and value['CPU_resources']['peak_RSS_bytes']<=2*2**30,'CPU bound exceeded')
    value['readout_plan_sha256']=stats.sha(args.plan)
    with args.output.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=value['status'],performance=value['performance'],CPU_resources=value['CPU_resources'])))


if __name__=='__main__':main()
