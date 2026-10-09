"""Default-off arithmetic-aware stable GELU backward six-update pilot reader.

Native control remains exact. Candidate gradients/states are fully compared,
with differences reported as arithmetic diagnostics rather than hash failures.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_gelu_product_sft_readout_v2_resume_20261008 as original

basis=original.prior.basis
joint,stats,quality,exact,norm=basis.joint,basis.stats,basis.quality,basis.exact,basis.norm
HERE,ROOT,require,argument=basis.HERE,basis.ROOT,basis.require,basis.argument
ENTRY=str(HERE/'e2b_gelu_product_backward_sft_resume_20261008.py')
ENTRY_SHA='2e2f284eb82144f65adc0adaaa04e6951e2fd7fe399c814315da69173a93951f'
STABLE_SHA='2dad726fa2e28596812b4f543fdce65f84d56007515792449fc15eba22104fe3'
PRIOR_READER_SHA='aea246e4eda3c877db34109fcc2240376a9ee08e3f894750ae07e5a3974d604e'


def gelu_witnesses(values,arm,plan,digest):
    require([v['rank'] for v in values]==list(range(6)),'Six GELU ranks required')
    for v in values:
        require(v['schema']=='e2b_gelu_product_SFT_runtime_v1' and v['gelu_arm']==arm and v['completed'] is True
            and v['candidate_active'] is (arm=='fused') and v['plan_sha256']==digest and v['entry_sha256']==ENTRY_SHA
            and v['kernel_sha256']==plan['source_sha256'][plan['gelu_kernel']] and v['original_MLP_method_restored'] is True
            and v['original_selected_norm_delegations']==1 and v['original_SFT_source_forks']==0
            and v['backward_arithmetic_native'] is (arm=='native') and v['activation_projection_order_preserved'] is True
            and v['automatic_promotion'] is False,'Stable firstorder/native-forward source/runtime scope differs')
        calls=v['calls']
        if arm=='native': require(calls=={},'Native control patched MLP')
        else:
            require(set(calls)=={'forward_6144','forward_12288'} and all(type(c) is int for c in calls.values())
                and 105<=calls['forward_6144']<=210 and 140<=calls['forward_12288']<=280,
                'Original narrow/wide forward/recompute scope differs')


def prerequisites(item,plan,prespec):
    for field in ('backward_numerical_admissions','backward_operation_plans'):
        require(plan[field]==prespec[field] and set(plan[field])=={'sm89','sm120'},'Both architecture prerequisites required')
    require(plan['source_sha256'][plan['stable_backward_kernel']]==STABLE_SHA,'Stable backward implementation changed')
    for arch,gpu,cap in (('sm89',2,[8,9]),('sm120',1,[12,0])):
        a=plan['backward_numerical_admissions'][arch]; p=plan['backward_operation_plans'][arch]
        for value in (a,p): require(plan['source_sha256'].get(value['path'])==value['sha256'],'Prerequisite outside executed closure')
        evidence,ad=joint.archived(item,a['path']); operation,pd=joint.archived(item,p['path'])
        require(ad==a['sha256'] and pd==p['sha256'],'Archived prerequisite pin changed')
        require(evidence['schema']=='e2b_gelu_product_backward_FP64_readout_v1'
            and evidence['status']=='FULL_ARRAY_FP64_LOCAL_BACKWARD_ASSESSED'
            and evidence['candidate_numerically_qualified_on_retained_cases'] is True
            and evidence['all_coordinates_and_rows_assessed'] is True
            and evidence['operation_plan_sha256']==pd and evidence['GPU_receipt']['gpus']==[gpu]
            and evidence['policy']=={'BF16_ULP_multiplier':1.5,'global_RMS_allowance':1e-6,'row_RMSE_multiplier':.0045}
            and evidence['automatic_promotion'] is False and evidence['training_quality_qualified'] is False
            and evidence['performance_qualified'] is False,'Independent prospective stable local VJP gate differs')
        require(operation['source_sha256'].get(plan['stable_backward_kernel'])==STABLE_SHA
            and operation['cases']==[['captured_narrow',7892,1],['duplicated_prefix_wide',1024,2]],
            'Operation source/case scope differs')
        require({(c['case'],c['tokens'],c['width']) for c in evidence['cases']}==
            {('captured_narrow',7892,6144),('duplicated_prefix_wide',1024,12288)},'Qualified narrow/synthetic-wide coverage differs')
        require(all(c['metrics']['candidate_'+o]['coordinate_and_row_gates_pass'] is True
            for c in evidence['cases'] for o in ('gG','gU')),'Full-array candidate metric gate differs')
        # Capability binding uses the frozen operation target contract supplied
        # prospectively; no metadata field is inferred from a GPU number.
        require(prespec['operation_target_contracts'][arch]=={'physical_GPU':gpu,'GPU_capability':cap},'Prospective architecture contract differs')
        for k,v in prespec['operation_identity_fields'][arch].items(): require(operation[k]==v,'Operation target identity differs: '+k)


def prepared_admit():
    require(stats.sha(Path(original.__file__))==PRIOR_READER_SHA,'Frozen exact reader helper changed')
    code=original.prepared_source()
    before='ENTRY = '+repr(original.prior.ENTRY); after='ENTRY = '+repr(ENTRY)
    require(code.count(before)==1,'Unique entry seam required'); code=code.replace(before,after,1)
    before='ENTRY_SHA = '+repr(original.prior.ENTRY_SHA)
    require(code.count(before)==1,'Unique source hash seam required'); code=code.replace(before,'ENTRY_SHA = '+repr(ENTRY_SHA),1)
    namespace={'__name__':'_stable_BW_unchanged_training_admission','__file__':str(Path(__file__).resolve()),
        'gelu_witnesses':gelu_witnesses,'prerequisites':prerequisites}
    exec(compile(code,str(Path(original.__file__)) + ':stable-BW-admission','exec'),namespace)
    return namespace['admit']


def archive_integrity(item):
    hashes=set(item['job']['source_sha256'].values())
    require(bool(hashes),'Empty executed source archive')
    for digest in sorted(hashes):
        require(stats.sha(item['path']/'sources'/digest)==digest,'Actually archived source bytes changed')
    return {'unique_archived_sources':len(hashes),'all_required_source_bytes_sha256_match':True}


def safetensors_header(path):
    with Path(path).open('rb') as stream:
        prefix=stream.read(8); require(len(prefix)==8,'Missing safetensors header')
        size=int.from_bytes(prefix,'little'); require(0<size<=2**20,'Unbounded safetensors header')
        payload=stream.read(size); require(len(payload)==size,'Truncated safetensors header')
    return json.loads(payload),8+size


def array_comparison(left,right):
    """Full finite BF16/F32 tensors, streaming F64 descriptive differences."""
    import numpy as np
    a,_=joint.tensor_file(Path(left)); b,_=joint.tensor_file(Path(right))
    require(a==b,'Arithmetic comparison tensor dtype/shape/offset coverage differs')
    _,ab=safetensors_header(Path(left)); _,bb=safetensors_header(Path(right))
    tensors={}; totals={'parameter':{},'exp_avg':{},'exp_avg_sq':{},'step':{}}
    for name,entry in a.items():
        dtype=entry['dtype']; shape=entry['shape']; count=math.prod(shape)
        rawtype='<u2' if dtype=='BF16' else '<u4'; start,end=entry['data_offsets']
        x=np.memmap(left,mode='r',dtype=rawtype,offset=ab+start,shape=(count,))
        y=np.memmap(right,mode='r',dtype=rawtype,offset=bb+start,shape=(count,))
        sx=sy=sd=cross=0.; unequal=0; maximum=0.; maxindex=0; valuex=valuey=0.
        for first in range(0,count,2**18):
            aa=x[first:first+2**18]; ba=y[first:first+2**18]
            if dtype=='BF16':
                xf=(aa.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
                yf=(ba.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
            else: xf=aa.view(np.float32).astype(np.float64); yf=ba.view(np.float32).astype(np.float64)
            require(bool(np.isfinite(xf).all()) and bool(np.isfinite(yf).all()),'Nonfinite exported arithmetic state')
            d=yf-xf; unequal+=int(np.count_nonzero(aa!=ba)); sx+=float(np.sum(xf*xf)); sy+=float(np.sum(yf*yf))
            sd+=float(np.sum(d*d)); cross+=float(np.sum(xf*yf))
            if d.size:
                i=int(np.argmax(np.abs(d))); error=float(abs(d[i]))
                if first==0 or error>maximum: maximum=error; maxindex=first+i; valuex=float(xf[i]); valuey=float(yf[i])
        category='parameter' if name.startswith('parameter_') or 'lora_' in name else name.rsplit('_',1)[-1]
        if name.endswith('exp_avg'):category='exp_avg'
        if name.endswith('exp_avg_sq'):category='exp_avg_sq'
        group=totals[category]; group['reference_square_sum']=group.get('reference_square_sum',0.)+sx
        group['candidate_square_sum']=group.get('candidate_square_sum',0.)+sy
        group['error_square_sum']=group.get('error_square_sum',0.)+sd; group['unequal_elements']=group.get('unequal_elements',0)+unequal
        tensors[name]={'shape':shape,'dtype':dtype,'elements':count,'unequal_elements':unequal,'reference_L2':math.sqrt(sx),
            'candidate_L2':math.sqrt(sy),'absolute_error_L2':math.sqrt(sd),'relative_L2':math.sqrt(sd/sx) if sx else None,
            'cosine':cross/math.sqrt(sx*sy) if sx and sy else None,'max_abs_error':maximum,
            'worst_coordinate':[int(i) for i in np.unravel_index(maxindex,shape)] if shape else [],'reference_at_worst':valuex,'candidate_at_worst':valuey,
            'finite':True,'descriptive_only_no_training_tolerance':True}
    for value in totals.values():
        if value: value['relative_L2']=math.sqrt(value['error_square_sum']/value['reference_square_sum']) if value['reference_square_sum'] else None
    ah,bh=stats.sha(Path(left)),stats.sha(Path(right))
    return {'reference_sha256':ah,'candidate_sha256':bh,'file_bytes_exact':ah==bh,
        'all_tensor_payloads_bytes_exact':all(v['unequal_elements']==0 for v in tensors.values()),'tensors':tensors,'categories':totals}


def candidate_state_comparisons(reference,candidate,expected):
    # Existing exact helper run against itself retains all100/400/6steps/finite
    # metadata gates; it is not presented as an equality test against control.
    validation=joint.verify_states(candidate,candidate,expected)
    comparisons={'adapters':array_comparison(reference['path']/'worker/adapters.full.safetensors',candidate['path']/'worker/adapters.full.safetensors'),'ranks':[]}
    for rank in range(6):
        comparisons['ranks'].append({'rank':rank,'state':array_comparison(reference['path']/f'worker/rank{rank}.training-state.safetensors',
            candidate['path']/f'worker/rank{rank}.training-state.safetensors'),
            'update1_gradients':array_comparison(reference['path']/f'worker/rank{rank}.gradients.safetensors',
            candidate['path']/f'worker/rank{rank}.gradients.safetensors')})
    identical=comparisons['adapters']['file_bytes_exact'] and all(r[k]['file_bytes_exact'] for r in comparisons['ranks'] for k in ('state','update1_gradients'))
    return {'independent_finite_coverage_validation':validation,'numeric_comparisons':comparisons,
        'all_saved_states_and_update1_gradients_bytes_exact':identical,'arithmetic_differences_alone_fail':False}


def trajectory_diagnostics(control,candidate):
    records=[]
    for rank,(a,b) in enumerate(zip(control['result']['per_rank'],candidate['result']['per_rank'])):
        for x,y in zip(a['rows'],b['rows']):
            for key in ('repetition','warmup','profiled','optimizer_step','batch_index','batch_sha256','input_tokens','target_tokens',
                'global_input_tokens','global_target_tokens','useful_model_training_flops_estimate'):
                require(x[key]==y[key],'Matched supervised objective/update coverage differs: '+key)
            require(y['nonzero_lora_a_gradient_count']>0 if y['repetition']>=2 else True,'Continuous candidate LoRA A gradient missing')
            records.append({'rank':rank,'repetition':y['repetition'],'loss_delta':y['global_loss_contribution']-x['global_loss_contribution'],
                'control_gradient_L2':x['adapter_grad_norm'],'candidate_gradient_L2':y['adapter_grad_norm'],
                'full100_parameter_gradient_hash_exact':x['gradient_sha256']==y['gradient_sha256'],
                'candidate_full100_parameter_gradient_sha256':y['gradient_sha256']})
    return records


def trajectory_exact(control,candidate):
    a,b=control['result'],candidate['result']
    require(len(a['per_rank'])==len(b['per_rank'])==6 and len(a['aggregate'])==len(b['aggregate'])==6,
        'Quality-reuse trajectory coverage differs')
    fields=joint.TRAJECTORY+('useful_linear_head_lora_ple_flops','algorithmic_attention_forward_and_backward_flops_estimate')
    rows=True
    for x,y in zip(a['per_rank'],b['per_rank']):
        require(x['rank']==y['rank'] and len(x['rows'])==len(y['rows'])==7,'Quality-reuse rank/update coverage differs')
        rows=rows and all(old[k]==new[k] for old,new in zip(x['rows'],y['rows']) for k in fields)
    aggregate=all(x[k]==y[k] for x,y in zip(a['aggregate'],b['aggregate'])
        for k in ('loss','batch_index','batch_sha256','input_tokens','target_tokens','useful_model_training_flops_estimate'))
    return {'all42_loss_gradient_rows_exact':rows,'all6_aggregate_loss_and_work_rows_exact':aggregate,
        'all_required_trajectory_fields_exact':rows and aggregate}


def quality_reuse_eligible(states,trajectory):
    return states['all_saved_states_and_update1_gradients_bytes_exact'] and trajectory['all_required_trajectory_fields_exact']


def analyze(prespec):
    admission=quality.pinned(prespec['selected_norm_admission']['path'],prespec['selected_norm_admission']['sha256'])
    require(admission['schema']=='e2b_fused_norm_SFT_pilot_readout_v1' and admission['norm_training_quality_pilot_supported'] is True
        and admission['automatic_promotion'] is False,'Selected norm admission changed')
    reference=stats.load_job(Path(prespec['reference_job']))
    for n in ('job.json','launch.json','receipt.json','worker/result.json'):
        p=reference['path']/n; require(stats.sha(p)==admission['evidence_sha256'][str(p)],'Reference changed')
    admit=prepared_admit(); jobs={};plans={};runtime={};archives={}
    for arm in ('native','fused'):
        jobs[arm]=stats.load_job(Path(prespec['jobs'][arm]));archives[arm]=archive_integrity(jobs[arm])
        plans[arm],expected,runtime[arm]=admit(jobs[arm],arm,prespec)
        joint.compare_identity(reference,jobs[arm])
        for rank in range(6): require(stats.read(jobs[arm]['path']/f'worker/rank{rank}.json')==
            {'rank':rank,'rows':jobs[arm]['result']['per_rank'][rank]['rows']},'Raw rank rows differ')
    exact.exact_trajectory(reference,jobs['native'],'native'); native_states=joint.verify_states(reference,jobs['native'],expected)
    native,candidate=jobs['native'],jobs['fused']; joint.compare_identity(native,candidate)
    require(joint.training_argv(plans['native']['sft_arguments'])==joint.training_argv(plans['fused']['sft_arguments']),'Matched learner arguments changed')
    for key in ('gpus','cpu_threads','worker_threads','max_ram_gib','max_gpu_memory_mib','environment','timeout_seconds','kind','diagnostic_timing','decision'):
        require(native['job'][key]==candidate['job'][key],'Matched isolated resources differ: '+key)
    for key in ('boot_id','loaded_driver','uuids','environment','cores'):require(native['launch'][key]==candidate['launch'][key],'Matched execution environment differs')
    require(datetime.fromisoformat(native['receipt']['finished_utc'])<=datetime.fromisoformat(candidate['launch']['started_utc'])
        and sum(x['receipt']['wall_seconds'] for x in jobs.values())<=180,'Performance overlap/pair cost failed')
    states=candidate_state_comparisons(native,candidate,expected); trajectories=trajectory_diagnostics(native,candidate)
    loops=[x['result']['measured_loop'] for x in (native,candidate)]
    exact_rows=trajectory_exact(native,candidate);reuse=quality_reuse_eligible(states,exact_rows)
    return {'schema':'e2b_stable_GELU_BW_arithmetic_SFT_readout_v1','status':'FINITE_ARITHMETIC_PILOT_ASSESSED_PROVISIONAL',
        'native_control_all42_loss_gradient_rows_full_states_exact':True,'native_exact_states':native_states,
        'candidate_states':states,'candidate_trajectory_diagnostics':trajectories,'runtime_witnesses':runtime,
        'candidate_arithmetic_change_permitted':True,'candidate_full_saved_states_exact':states['all_saved_states_and_update1_gradients_bytes_exact'],
        'candidate_exact_trajectory_diagnostics':exact_rows,'archived_source_integrity':archives,
        'performance':{'native':loops[0],'fused':loops[1],'throughput_change_pct':100*(loops[1]['input_tokens_per_second']/loops[0]['input_tokens_per_second']-1),
            'training_energy_change_pct':100*(loops[1]['joules']/loops[0]['joules']-1),
            'scope':'Matched isolated original36inputs/sixupdates/raw6board energy and training-loop intervals; nonlinear work is outside model-useful-FLOP estimate.'},
        'quality_reuse':{'eligible':reuse,'prior_selected_norm_admission':prespec['selected_norm_admission'],
            'scored_candidate_adapter':False,'scope':'Prior native quality reusable only if complete saved states/update1 gradient files AND all42 loss/gradient rows and six aggregate rows exactly reproduce selectedNorm via the verified native control; no new quality evidence.'},
        'local_backward_numerical_admissions':prespec['backward_numerical_admissions'],'training_quality_qualified':False,
        'automatic_promotion':False,'hardware_limit_proven':False,'original_strict_compact_failure_retained':True,
        'original_native_GELU_BW_failures_retained':True,'update6_gradient_payloads_retained':False,
        'evidence_sha256':{str(x['path']/n):stats.sha(x['path']/n) for x in jobs.values()
            for n in ('job.json','launch.json','receipt.json','worker/result.json')},
        'limitations':['Firstorder stable VJP arithmetic changes whole training gradients; final hash differences are descriptive, not error proof.',
            'The FP64 prerequisites cover actual narrow and duplicated-prefix wide, not actual captured wide inputs.',
            'Only update1 full gradients are exported; all42 full100-gradient hashes/norms cover later updates.',
            'No heldout/convergence/repair/time-to-equivalent-quality claim or automatic best selection.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run: print(json.dumps({'dispatch_allowed':False,'Torch_imported':'torch' in sys.modules,'payload_reads':0,'GPU_calls':0}));return
    require(a.plan and a.output and not a.output.exists() and len(os.sched_getaffinity(0))==2,'Fresh two-core reader required')
    spec=stats.read(a.plan);require(spec['schema']=='e2b_stable_GELU_BW_SFT_readout_preparation_v1' and spec['dispatch_admitted'] is True,'Root CPU admission required')
    require(stats.sha(Path(__file__))==spec['reader_sha256'],'Frozen reader source changed')
    for n,d in spec['source_sha256'].items():require(stats.sha(Path(n))==d,'Frozen helper/policy changed')
    start=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('Stable SFT CPU120s')));signal.alarm(120)
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='2'
    result=analyze(spec);require('torch' not in sys.modules and 'triton' not in sys.modules,'GPU framework entered reader')
    result['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-start,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'Torch_imported':False,'NumPy_CPU_only':'numpy' in sys.modules,'GPU_calls':0}
    require(result['CPU_resources']['wall_seconds']<=120 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'CPU budget failed')
    result['reader_sha256']=stats.sha(Path(__file__));result['reader_plan_sha256']=stats.sha(a.plan)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.alarm(0);print(json.dumps({'status':result['status'],'CPU_resources':result['CPU_resources']}))


if __name__=='__main__':main()
