"""Default-off CPU scalar analysis; consumes earned readouts, never raw traces."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).parent.resolve()
ROOT=HERE.parents[2]
STEM='sft31-complete-update-bottleneck-resume-20261009-'
PREP=HERE/(STEM+'preparation-v1.json')
ADMITTED=HERE/(STEM+'admitted-plan-v1.json')
OUTPUT=HERE/(STEM+'result-v1.json')
GPU_QUALIFIED_SHA='7565401e3326bec075edad579767bf8f8ff92b37c3fe0298faae9d4fb09d04af'


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    require(Path(path).stat().st_size<=32*2**20,'Bounded scalar metadata file')
    return json.loads(Path(path).read_text())


def summarize(result):
    require(result['status']=='QUALIFIED_SINGLE_RANK_COMPLETE_UPDATE_TRACE_ASSESSED'
        and result['qualification_SHA']==GPU_QUALIFIED_SHA,'Same earned actual profile/qualification')
    t=result['timeline'];p=result['source_profile'];coverage=p['coverage']
    require(coverage['target']==.95 and coverage['temporal_only_promotion'] is False,'Original separate attribution gates')
    require(abs(t['GPU_busy_union_us']+t['GPU_idle_union_us']-t['complete_update_trace_us'])<=1e-6,
        'Complete local timeline partitions must reconcile')
    groups=Counter();kernels=Counter();head=0.;nccl_counts=Counter()
    for group in p['groups']:
        groups[(group['module_class'],group['phase'])]+=group['CUDA_duration_us']
        kernels[group['kernel_name']]+=group['CUDA_duration_us']
        if group['module_name'].endswith('lm_head'):head+=group['CUDA_duration_us']
        if 'nccl' in group['kernel_name'].lower():nccl_counts[group['kernel_name']]+=group['count']
    window=t['complete_update_trace_us']
    return {'rank':result['rank'],'coverage':coverage,'timeline':t,'raw_event_counts':result['raw_event_counts'],
        'useful_FLOPs':result['useful_FLOPs'],'useful_TFLOPs_per_second_profile_window':result['useful_FLOPs']/window/1e6,
        'logical_packed_H2D_input_bytes':result['logical_packed_H2D_input_bytes'],
        'logical_packed_upload_bytes_per_profile_second':result['logical_packed_H2D_input_bytes']/window*1e6,
        'raw_copy_bytes_known':result['raw_copy_bytes_known'],'raw_copy_bytes_unknown_event_count':result['raw_copy_bytes_unknown_event_count'],
        'attributed_head_kernel_sum_us':head,'attributed_NCCL_counts':dict(nccl_counts),
        'attributed_class_phase_kernel_sums':[{'class':k[0],'phase':k[1],'us':v} for k,v in groups.most_common(12)],
        'attributed_top_kernel_sums':[{'name':k,'us':v} for k,v in kernels.most_common(8)],
        'unknown_kernel_counts':p['unknown_kernel_counts'],'unknown_kernel_duration_us':p['unknown_kernel_duration_us'],
        'CPU_launch_and_wait_diagnostics':p['CPU_launch_and_wait_diagnostics'],
        'causal_class_ranking_qualified':coverage['verified_alternative_gate_pass'],
        'limits':['Kernel-class sums include overlap; nested CPU scopes are inclusive and host-event sums repeat multikernel launches.',
            'Native aggregate group metadata is representative of its first source call, not every grouped call geometry.',
            'NCCL executed duration may include synchronization/readiness waits; no per-link traffic or straggler cause follows.',
            'FLOPs estimate excludes replay and optimizer work; useful nominal MFU is not a shape-specific physical ceiling.',
            'Logical packed uploads and mixed memcpy/memset metadata do not establish PCIe wire or GPU DRAM bandwidth.']}


def endpoint_summary(x):
    require(x['status']=='PRESPECIFIED_SELECTED6_MAPPED8_ENDPOINTS_ASSESSED' and x['quality_qualified'] is True,
        'Actual qualified terminal6/8 context')
    stages={}
    for arm,a in x['arms'].items():
        setup=max(z['setup_energy']['seconds'] for z in a['result']['per_rank'])
        warmup=max(z['rows'][0]['step_seconds'] for z in a['ranks'])
        evaluation=sum(z['seconds'] for z in x['stage_energy'][arm]['evaluation'].values())
        loop=x['actual_training_loop'][arm]['seconds'];whole=x['actual_whole_queue_wall'][arm]
        stages[arm]={'setup_seconds_maxrank':setup,'warmup_seconds_maxrank':warmup,'native_evaluation_seconds':evaluation,
            'training_loop_seconds':loop,'whole_queue_seconds':whole,'reconciliation_residual_seconds':whole-setup-warmup-evaluation-loop,
            'training_loop_joules':x['actual_training_loop'][arm]['joules'],
            'complete_child_board_joules':sum(z['joules'] for z in x['complete_child_board_intervals'][arm])}
    return {'stages':stages,'candidate_minus_control':{k:stages['retain'][k]-stages['control'][k] for k in stages['control']},
        'quality_qualified':True,'scope':'Observed independently initialized terminal6/8 only. Stage-max reconciliation is a diagnostic; residual is unclassified. Setup difference has no replicated causal attribution. Native eval remains original44/23repo and .01 bootstrap criterion.'}


def admit(plan):
    prep=read(PREP);require(prep['default_off'] is True and prep['dispatch_allowed'] is False,'Held original prep')
    require(set(plan)==set(prep)|{'root_source_admission'} and plan['default_off'] is False and plan['dispatch_allowed'] is True,
        'Explicit new root CPU admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','rank_bindings')),
        'Protected analysis fields')
    require(len(plan['rank_bindings'])==6 and [b['rank'] for b in plan['rank_bindings']]==list(range(6)), 'All six actual readouts')
    extra={str(PREP):sha(PREP),plan['root_source_admission']['path']:plan['root_source_admission']['sha256']}
    for rank,b in enumerate(plan['rank_bindings']):
        require(set(b)=={'rank','result','job','receipt','producer_AP'}, 'Exact scalar/closed producer binding')
        require(b['result']['path']==prep['rank_results'][rank] and b['job']['path']==prep['rank_jobs'][rank]+'/job.json'
            and b['receipt']['path']==prep['rank_jobs'][rank]+'/receipt.json', 'Same prespecified v4/v5 mixed readouts')
        for key in ('result','job','receipt','producer_AP'):
            link=b[key];require(set(link)=={'path','sha256'},'Pinned link schema');extra[link['path']]=link['sha256']
        job,receipt,ap=read(b['job']['path']),read(b['receipt']['path']),read(b['producer_AP']['path'])
        require(receipt['exit_code']==0 and receipt['timed_out'] is False and receipt['reason']=='completed'
            and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=120,'Actual C0 bounded CPU readout')
        command=job['command'];require(command[command.index('--rank')+1]==str(rank)
            and command[command.index('--phase')+1]=='trace' and command[command.index('--plan')+1]==b['producer_AP']['path']
            and command[command.index('--qualified-sha')+1]==GPU_QUALIFIED_SHA
            and command[command.index('--output')+1]==b['result']['path'], 'Actual same-profile trace reader argv')
        require(receipt['command']==command and receipt['label']==job['label'],'Same actual producer receipt/command')
        require(job['gpus']==[] and job['kind']=='cpu' and job['cpu_threads']==job['worker_threads']==1
            and job['timeout_seconds']==120 and job['max_ram_gib']==2 and job['dispatch_allowed'] is True,
            'Original CPU reader resources/source scope')
        require(command[1]==prep['producer_readers'][str(rank)]['path'] and job['source_sha256'][command[1]]==prep['producer_readers'][str(rank)]['sha256']
            and job['source_sha256']=={**ap['source_sha256'],b['producer_AP']['path']:b['producer_AP']['sha256']},'Exact producer reader/AP source closure')
    require(plan['source_sha256']=={**prep['source_sha256'],**extra},'Exact scalar-analysis source closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned source/scalar metadata changed:'+path)


def run(plan):
    admit(plan);ranks=[]
    for binding in plan['rank_bindings']:
        x=read(binding['result']['path']);require(x['rank']==binding['rank'],'Rank result identity')
        ranks.append(summarize(x));del x
    endpoint=endpoint_summary(read(plan['endpoint']['path']))
    return {'status':'SIX_SOURCE_BOUND_SCALAR_PROFILES_ASSESSED','ranks':ranks,'endpoint_pipeline':endpoint,
        'all_six_original_strict95_pass':all(r['coverage']['old_strict_same_thread_gate_pass'] for r in ranks),
        'all_six_verified_flow95_pass':all(r['coverage']['verified_alternative_gate_pass'] for r in ranks),
        'ranked_next_decisions':[
            {'priority':1,'decision':'CPU-only retained record_param_comms scalar extraction; actual collective input/output elements/dtypes distinguish small LoRA RS from dense BF16 AG. Do not infer NCCL wire bandwidth.',
             'budget':'CPU1/math1/AS+RSS256MiB/110inner120outer/GPU[]/disk2MiB; one predeclared retained trace, no model, source annotations/counters unchanged.'},
            {'priority':2,'decision':'Exact row-first startup loader feasibility/slice byte screen; current loader repeats full CPU decompression/cast and full device transfer before sharding. Setup dominates observed lost whole-worker gain, but causal startup phase remains uninstrumented.',
             'budget':'HELD representative CPU operation:CPU1/math1/RSS4GiB/AS64GiB for checkpoint mappings/110inner120outer/disk1GiB/noGPU. Full-model initialization not authorized by this result.'},
            {'priority':3,'decision':'Use actual collective sizes and current mapped-cache source to decide whether bounded two-layer ignored-frozen-weight forward/eval or readiness experiment merits GPU allocation. Existing FULL60 compressed-owner2.45% slowdown and gate/up2.27% gain remain distinct prior evidence; no identical repeats.',
             'budget':'Only after CPU evidence; prospective two-real-layer all6 diagnostic CPU24/math4/RAM48GiB/VRAM4GiB per card/120worker150queue. No full model or heldout scorer.'},
            {'priority':4,'decision':'Current-source complete-update DRAM/PCIe profiling if movement remains material; inspect working PM collector coverage/UUID/source contracts. Historical one-GPU rates cannot be substituted. CCE needs head fraction and separate same-input gradient/scorer qualification.',
             'budget':'Source preparation only here; future exclusive all6 hardware capture requires its own cost/source/memory/coverage admission.'}],
        'physical_limits':{'current_GPU_DRAM_B_per_s':None,'current_PCIe_wire_B_per_s':None,'current_shape_compute_ceiling':None,
            'CPU_ready_or_crossrank_straggler_cause':None,'hardware_limit_proven':False},
        'scope':'Same qualified one-update profile; timings diagnostic. Low attribution gates remain failed. No trace reread, model/tensor payload, framework/GPU call, recipe change or global best promotion.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"GPU_calls":0,"trace_reads":0}');return
    require(a.plan==ADMITTED and a.output==OUTPUT and not a.output.exists() and len(os.sched_getaffinity(0))==1 and not os.environ.get('CUDA_VISIBLE_DEVICES')
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU1/math1/emptyCUDA fresh analysis')
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Scalar analysis110s')));signal.alarm(110)
    started=time.monotonic();result=run(read(a.plan));result['CPU']={'affinity':sorted(os.sched_getaffinity(0)),'seconds':time.monotonic()-started,
        'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'framework_imports':0,'GPU_calls':0,'trace_reads':0}
    require(result['CPU']['VmHWM_bytes']<=256*2**20,'Original analysis RSS envelope')
    with a.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(result['status'])


if __name__=='__main__':main()
