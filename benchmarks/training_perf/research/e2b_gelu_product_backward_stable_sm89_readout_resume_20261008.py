"""Default-off full-array FP64 local GELU VJP qualification; CPU only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKER = HERE/'e2b_gelu_product_backward_stable_sm89_operation_resume_20261008.py'
UUID = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
CASES = [['captured_narrow',7892,1],['duplicated_prefix_wide',1024,2]]
POLICY = {'BF16_ULP_multiplier':1.5,'global_RMS_allowance':1e-6,'row_RMSE_multiplier':.0045}
OUTPUTS = {'native_gG','native_gU','native_gA','candidate_gG','candidate_gU'}


def require(ok, reason):
    if not ok: raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def unique(pairs):
    require(len({k for k,_ in pairs})==len(pairs),'Duplicate JSON key')
    return dict(pairs)


def read(path): return json.loads(Path(path).read_text(),object_pairs_hook=unique)


def pin(value):
    require(sha(value['path'])==value['sha256'],'Source/evidence pin changed')
    return read(value['path'])


def ir_boundary(source):
    """Check six ordered BF16 pointers and the actual gA round-trip dependency."""
    signatures=re.findall(r'tt.func public @_backward\((.*?)\) attributes',source)
    require(len(signatures)==1,'Unique backward TTIR signature required')
    args=re.findall(r'(%[\w]+): !tt.ptr<bf16>',signatures[0])
    require(len(args)==len(set(args))==6,'Six ordered BF16 pointer arguments required')
    scalar_args=set(re.findall(r'(%[\w]+): i32',signatures[0]))
    require(len(scalar_args)==1,'Exactly one scalar extent required')
    definitions={}
    for line in source.splitlines():
        match=re.match(r'\s*(%[\w]+) = (.+)',line)
        if match:
            name,rhs=match.groups();require(name not in definitions,'SSA reassignment')
            definitions[name]=rhs.split(' loc(')[0]
    def deps(name,stop=None):
        if name==stop: return {stop}
        if name in args: return {name}
        if name in scalar_args: return set()
        require(name in definitions,'Unbound SSA value')
        return set().union(*(deps(n,stop) for n in re.findall(r'%[\w]+',definitions[name])))
    products=[n for n,rhs in definitions.items() if rhs.startswith('arith.mulf ') and deps(n)=={args[1],args[3]}]
    require(len(products)==1,'Unique gZ*U product required')
    product=products[0]
    trunc=[n for n,rhs in definitions.items() if re.match(r'arith.truncf '+re.escape(product)+r' : tensor<\d+xf32> to tensor<\d+xbf16>',rhs)]
    require(len(trunc)==1,'gA F32 to BF16 boundary required')
    ext=[n for n,rhs in definitions.items() if re.match(r'arith.extf '+re.escape(trunc[0])+r' : tensor<\d+xbf16> to tensor<\d+xf32>',rhs)]
    require(len(ext)==1,'Represented gA BF16 to F32 required')
    uses=[n for n,rhs in definitions.items() if product in re.findall(r'%[\w]+',rhs)]
    require(uses==trunc,'Unrounded gA product bypasses BF16 boundary')
    stores=re.findall(r'tt.store (%[\w]+), (%[\w]+), (%[\w]+)',source)
    require(len(stores)==2,'Exactly two masked gradient stores required')
    found={}
    for pointer,value,mask in stores:
        destination=deps(pointer)&set(args)
        require(len(destination)==1,'Ambiguous store pointer')
        found[next(iter(destination))]=(value,mask)
    require(set(found)==set(args[4:]),'gG/gU output order differs')
    require(deps(found[args[4]][0])=={args[0],args[1],args[3]}
        and ext[0] in deps(found[args[4]][0],ext[0]),'gG must consume represented gA and G')
    require(deps(found[args[5]][0])=={args[2],args[3]},'gU must consume gZ*A only')
    require(found[args[4]][1]==found[args[5]][1],'Both outputs require same tail mask')
    return {'represented_BF16_gA_boundary':True,'ordered_pointer_args':args,
        'gA_product':product,'gA_BF16':trunc[0],'gA_represented_F32':ext[0],
        'native_final_instruction_identity_proven':False}


def admission(plan):
    b=plan['operation'];job=Path(b['job']);manifest=pin(b['manifest']);executed=pin(b['admitted_plan']);prep=pin(b['preparation'])
    launch,receipt=read(job/'launch.json'),read(job/'receipt.json')
    require(read(job/'job.json')==manifest and sha(job/'job.json')==b['manifest']['sha256']==launch['job_sha256']
        and manifest['label']==job.name==receipt['label']==plan['expected_job_label'],'Actual manifest/label differs')
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',b['admitted_plan']['path'],'--output','{output}']
    require(manifest['command']==command and launch['command']==receipt['command']==[n.replace('{output}',str(job/'worker')) for n in command]
        and manifest['decision']==launch['decision']==receipt['decision'],'Actual command/decision differs')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment']=={}
        and manifest['gpus']==launch['gpus']==receipt['gpus']==[2] and launch['uuids']==[UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID and len(launch['cores'])==1,'Actual allocation differs')
    require(manifest['cpu_threads']==manifest['worker_threads']==1 and manifest['max_ram_gib']==8
        and manifest['timeout_seconds']==180 and manifest['max_gpu_memory_mib']=={'2':4096},'GPU job resource caps differ')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180,'GPU receipt failed')
    require(executed['dispatch_allowed'] is True and prep['dispatch_allowed'] is False
        and executed['default_off'] is prep['default_off'] is True,'Explicit original admission differs')
    for name,value in prep.items():
        if name not in ('dispatch_allowed','source_sha256'): require(executed[name]==value,'Original protected field changed: '+name)
    require({n:v for n,v in executed.items() if n not in prep}==b['root_metadata'],'Exact root metadata differs')
    sources={**prep['source_sha256'],b['preparation']['path']:b['preparation']['sha256'],**b['root_sources']}
    require(executed['source_sha256']==sources and manifest['source_sha256']==launch['source_sha256']==
        {**sources,b['admitted_plan']['path']:b['admitted_plan']['sha256']},'Exact source closure differs')
    for digest in set(manifest['source_sha256'].values()): require(sha(job/'sources'/digest)==digest,'Archived source changed')
    require(executed['cases']==CASES and executed['policy']==POLICY and read(job/'worker/executed-plan.json')==executed,
        'Original cases/policy/executed plan differs')
    runtime=read(job/'worker/backward-operation.json')
    require(runtime['schema']=='e2b_gelu_product_backward_operation_v1' and runtime['completed'] is True
        and runtime['plan_sha256']==b['admitted_plan']['sha256'] and runtime['UUID']==UUID and runtime['capability']==[8,9]
        and runtime['CPU_affinity']==launch['cores'] and 0<runtime['worker_seconds']<=120
        and 0<runtime['peak_RSS_bytes']<=8*2**30 and 0<runtime['peak_allocator_reserved_bytes']<=3.5*2**30,
        'Actual runtime/capability/inner resources differ')
    require(len(runtime['inherited_leases'])==len(set(runtime['inherited_leases']))==2
        and all(type(n) is int and n>=3 for n in runtime['inherited_leases']),'Two source-bound lease FDs required')
    require(runtime['timing_diagnostic_only'] is True and all(runtime[n] is False for n in
        ('numerical_qualified','training_quality_qualified','automatic_promotion')),'Original scope flags differ')
    require([[s['case'],s['tokens'],s['repeat_width']] for s in runtime['stages']]==CASES,'Two-case runtime coverage differs')
    return job,executed,runtime,receipt


def artifacts(worker,runtime):
    cache=worker/'triton-cache';require(cache.is_dir() and not any(p.is_symlink() for p in cache.rglob('*')),'Nonsymlink fresh JIT cache required')
    inventory={str(p.relative_to(worker)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(cache.rglob('*')) if p.is_file()}
    require(inventory==runtime['JIT_artifacts'] and all(v['bytes']<=64*2**20 for v in inventory.values()),'Actual JIT artifact inventory differs')
    evidence={};targets=[]
    for name,value in inventory.items():
        if name.endswith('.ttir'): evidence[name]={'sha256':value['sha256'],**ir_boundary((worker/name).read_text())}
        if name.endswith('.ptx'):
            found=re.findall(r'\.target\s+(sm_[\w]+)',(worker/name).read_text())
            require(found==['sm_89'],'Compiled PTX target differs');targets+=found
            evidence[name]={'sha256':value['sha256'],'target':found[0],'native_instruction_identity_proven':False}
    require(targets and any(n.endswith('.ttir') for n in evidence) and any(n.endswith('.cubin') for n in inventory),'TTIR/PTX/cubin required')
    return {'inventory':inventory,'semantics':evidence}


def reference(gate,up,activation,incoming):
    from sft31_sdpa_fp64_reference_v1 import rounding
    da,bits,_=rounding(incoming*up)
    beta=math.sqrt(2/math.pi);kappa=.044715
    t=np.tanh(beta*(gate+kappa*gate*gate*gate))
    derivative=.5*(1+t)+.5*gate*(1-t*t)*beta*(1+3*kappa*gate*gate)
    return {'gG':da*derivative,'gU':incoming*activation},bits


def inputs(original,start,end,width):
    from sft31_attention_tail_audit_v1 import values
    return [np.tile(values(original[n][0,start:end]),(1,width)) for n in ('G','U','A','gZ')]


def metric(reference,actual,bits,rms):
    from sft31_sdpa_fp64_reference_v1 import rounding
    floor,floorbits,spacing=rounding(reference)
    delta=np.abs(actual-reference);budget=POLICY['BF16_ULP_multiplier']*spacing+POLICY['global_RMS_allowance']*rms
    rowrms=np.sqrt(np.mean(reference*reference,axis=1));rowerror=np.sqrt(np.mean((actual-reference)**2,axis=1))
    return {'delta':delta,'budget':budget,'violations':delta>budget,'row_rms':rowrms,'row_rmse':rowerror,
        'row_violations':rowerror>POLICY['row_RMSE_multiplier']*rowrms,'floor_error':floor-reference,
        'direct_floor_bits':floorbits,'floor_mismatches':bits!=floorbits}


def summarize_case(original,outputs,tokens,width):
    from sft31_attention_tail_audit_v1 import values
    sums={n:0. for n in ('gG','gU')};elements=tokens*6144*width
    for begin in range(0,tokens,32):
        ref,_=reference(*inputs(original,begin,min(begin+32,tokens),width))
        for n in sums:sums[n]+=float(np.sum(ref[n]*ref[n]))
    rms={n:math.sqrt(sums[n]/elements) for n in sums}
    summaries={}
    for name in ('native_gG','native_gU','candidate_gG','candidate_gU'):
        summaries[name]={'elements':elements,'element_violations':0,'row_violations':0,'nonfinite_elements':0,
            'reference_RMS':rms[name.split('_')[1]],'error_square_sum':0.,'floor_square_sum':0.,
            'direct_BF16_floor_mismatches':0,'native_candidate_bit_mismatches':0,'significant_error_count':0,
            'exact_zero_reference_rows':0,'nonzero_error_on_exact_zero_rows':0,'max_abs_error':0.,'max_budget_ratio':0.,'max_row_rmse_over_row_rms':0.,
            'absolute_error_log2_histogram':{},'first_32_element_violations':[],'largest_32_absolute_errors':[],
            'worst_32_row_errors':[],'row_ratios':[]}
    da_mismatches=0;captured_da_mismatches=0;captured_du_mismatches=0
    for begin in range(0,tokens,32):
        end=min(begin+32,tokens);ref,dabits=reference(*inputs(original,begin,end,width))
        da_mismatches+=int(np.count_nonzero(outputs['native_gA'][0,begin:end]!=dabits))
        captured_da_mismatches+=int(np.count_nonzero(outputs['native_gA'][0,begin:end]!=np.tile(original['gA'][0,begin:end],(1,width))))
        captured_du_mismatches+=int(np.count_nonzero(outputs['native_gU'][0,begin:end]!=np.tile(original['gU'][0,begin:end],(1,width))))
        for name,s in summaries.items():
            n=name.split('_')[1];bits=np.asarray(outputs[name][0,begin:end]);actual=values(bits);m=metric(ref[n],actual,bits,rms[n])
            require(np.isfinite(ref[n]).all(),'FP64 reference nonfinite')
            s['nonfinite_elements']+=int(np.count_nonzero(~np.isfinite(actual)))
            s['element_violations']+=int(m['violations'].sum());s['row_violations']+=int(m['row_violations'].sum())
            s['error_square_sum']+=float(np.sum((actual-ref[n])**2));s['floor_square_sum']+=float(np.sum(m['floor_error']**2))
            s['direct_BF16_floor_mismatches']+=int(m['floor_mismatches'].sum())
            s['native_candidate_bit_mismatches']+=int(np.count_nonzero(bits!=outputs[('candidate_' if name.startswith('native') else 'native_')+n][0,begin:end]))
            s['significant_error_count']+=int((m['delta']>POLICY['global_RMS_allowance']*rms[n]).sum())
            s['max_abs_error']=max(s['max_abs_error'],float(m['delta'].max()))
            ratio=np.divide(m['delta'],m['budget'],out=np.zeros_like(m['delta']),where=m['budget']!=0)
            rowratio=np.divide(m['row_rmse'],m['row_rms'],out=np.zeros_like(m['row_rmse']),where=m['row_rms']!=0)
            s['nonzero_error_on_exact_zero_rows']+=int(((m['row_rms']==0)&(m['row_rmse']!=0)).sum())
            s['max_budget_ratio']=max(s['max_budget_ratio'],float(ratio.max()))
            s['max_row_rmse_over_row_rms']=max(s['max_row_rmse_over_row_rms'],float(rowratio.max()))
            s['exact_zero_reference_rows']+=int((m['row_rms']==0).sum());s['row_ratios'].extend(rowratio.tolist())
            exponents,counts=np.unique(np.frexp(m['delta'])[1],return_counts=True)
            for exponent,count in zip(exponents,counts):
                key=str(int(exponent));s['absolute_error_log2_histogram'][key]=s['absolute_error_log2_histogram'].get(key,0)+int(count)
            def coordinate(row,dim):
                return {'row':begin+int(row),'feature':int(dim),'reference64':float(ref[n][row,dim]),'actual':float(actual[row,dim]),
                    'actual_bits':f'{int(bits[row,dim]):04x}','ideal_BF16_bits':f'{int(m['direct_floor_bits'][row,dim]):04x}',
                    'absolute_error':float(m['delta'][row,dim]),'coordinate_budget':float(m['budget'][row,dim])}
            room=32-len(s['first_32_element_violations'])
            s['first_32_element_violations'] += [coordinate(*c) for c in np.argwhere(m['violations'])[:room]]
            flat=m['delta'].ravel();indices=np.argpartition(flat,-min(32,flat.size))[-min(32,flat.size):]
            s['largest_32_absolute_errors']+= [coordinate(*np.unravel_index(int(i),m['delta'].shape)) for i in indices]
            s['largest_32_absolute_errors']=sorted(s['largest_32_absolute_errors'],key=lambda c:(-c['absolute_error'],c['row'],c['feature']))[:32]
            s['worst_32_row_errors'] += [{'row':begin+i,'reference_RMS':float(m['row_rms'][i]),'RMSE':float(m['row_rmse'][i]),
                'RMSE_over_row_RMS':float(rowratio[i]),'budget':float(.0045*m['row_rms'][i])} for i in range(end-begin)]
            s['worst_32_row_errors']=sorted(s['worst_32_row_errors'],key=lambda c:(-c['RMSE_over_row_RMS'],c['row']))[:32]
    for name,s in summaries.items():
        denom=sums[name.split('_')[1]]
        s['relative_L2']=math.sqrt(s.pop('error_square_sum')/denom) if denom else 0.
        s['ideal_BF16_floor_relative_L2']=math.sqrt(s.pop('floor_square_sum')/denom) if denom else 0.
        s['row_ratio_percentiles']=dict(zip(('p50','p95','p99','max'),np.quantile(s.pop('row_ratios'),(.5,.95,.99,1)).tolist()))
        s['coordinate_and_row_gates_pass']=s['element_violations']==s['row_violations']==s['nonfinite_elements']==0
        s['histogram_definition']='frexp exponent e bins [2**(e-1),2**e); exponent0 also contains exactzero; full coordinates counted'
        s['native_bits_and_ideal_rounding_floor_are_diagnostics_only']=True
    return {'full_same_represented_BF16_boundary_pass':da_mismatches==captured_da_mismatches==captured_du_mismatches==0,
        'native_gA_vs_exact_product_RNE_mismatches':da_mismatches,'native_gA_vs_capture_mismatches':captured_da_mismatches,
        'native_gU_vs_capture_mismatches':captured_du_mismatches,'metrics':summaries}


def analyze(plan):
    from e2b_gelu_product_autograd_readout_v3_resume_20261008 import scan
    job,executed,runtime,receipt=admission(plan);worker=job/'worker';jit=artifacts(worker,runtime)
    capture=pin(plan['capture_admission']);fixture=executed['fixture']
    require(capture['status']=='NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
        and capture['eligible_for_paired_mul_operation'] is True and fixture['sha256']==capture['fixture']['file_sha256'],'Original capture admission differs')
    require(sha(fixture['path'])==fixture['sha256'],'Original fixture bytes changed')
    original_meta=scan(fixture['path'],{'G','U','A','Z','gZ','gA','gU'},[1,7892,6144],{'G','U','A','gZ','gA','gU'})
    require(original_meta['header_sha256']==capture['fixture']['header_sha256'] and original_meta['bytes']==capture['fixture']['bytes'],
        'Original fixture header/extent differs')
    for n,v in original_meta['tensors'].items():require(v['finite'] and v['payload_sha256']==capture['fixture']['tensors'][n]['payload_sha256'],'Original represented input differs')
    def mapped(path,metadata):
        return {n:np.memmap(path,mode='r',dtype='<u2',offset=metadata['base']+v['data_offsets'][0],shape=tuple(v['shape'])) for n,v in metadata['tensors'].items()}
    original=mapped(fixture['path'],original_meta);cases=[]
    for stage in runtime['stages']:
        name,tokens,width=stage['case'],stage['tokens'],stage['repeat_width'];proof=worker/(name+'.safetensors')
        require(stage['proof']==str(proof) and sha(proof)==stage['proof_sha256'] and stage['synthetic_input']==(width==2)
            and stage['native_captured_gA_gU_exact'] is True,'Actual proof/geometry witness differs')
        meta=scan(proof,OUTPUTS,[1,tokens,6144*width]);require(set(stage['tensors'])==OUTPUTS,'Output metadata coverage differs')
        for n,v in meta['tensors'].items():require(v['finite'] and stage['tensors'][n]=={'shape':v['shape'],'dtype':'torch.bfloat16','bytes_sha256':v['payload_sha256']},'Actual output hash/finite/shape differs')
        result=summarize_case(original,mapped(proof,meta),tokens,width)
        require(result['full_same_represented_BF16_boundary_pass'],'Original represented gA/gU boundary failed')
        blocks=stage['blocks'];require([b['arm'] for b in blocks]==['native','candidate','candidate','native']
            and all(b['calls']==32 and math.isfinite(b['CUDA_event_ms']) and b['CUDA_event_ms']>0
                and math.isfinite(b['wall_seconds']) and b['wall_seconds']>0 for b in blocks),'Diagnostic ABBA blocks differ')
        timing={arm:{'CUDA_event_ms_per_call':math.fsum(b['CUDA_event_ms'] for b in blocks if b['arm']==arm)/64,
            'wall_seconds_per_call':math.fsum(b['wall_seconds'] for b in blocks if b['arm']==arm)/64} for arm in ('native','candidate')}
        cases.append({'case':name,'tokens':tokens,'width':6144*width,'synthetic_input':width==2,'proof_sha256':stage['proof_sha256'],
            **result,'raw_diagnostic_blocks':blocks,'diagnostic_API_timing':timing,
            'candidate_slower_in_both_diagnostic_metrics':all(timing['candidate'][m]>timing['native'][m] for m in timing['native'])})
    qualified={arm:all(c['metrics'][arm+'_'+n]['coordinate_and_row_gates_pass'] for c in cases for n in ('gG','gU')) for arm in ('native','candidate')}
    return {'schema':'e2b_gelu_product_backward_FP64_readout_v1','job':str(job),'GPU_receipt':receipt,'operation_plan_sha256':runtime['plan_sha256'],
        'status':'FULL_ARRAY_FP64_LOCAL_BACKWARD_ASSESSED','cases':cases,'compiled_semantics':jit,'policy':POLICY,
        'row_policy_denominator':'each full feature row referenceRMS; exact-zero row budget0',
        'native_numerically_qualified_on_retained_cases':qualified['native'],'candidate_numerically_qualified_on_retained_cases':qualified['candidate'],
        'both_arms_all_coordinate_and_row_gates_pass':all(qualified.values()),'all_coordinates_and_rows_assessed':True,
        'reference':'FP64 true GELU_tanh derivative; represented BF16_RNE(gZ*U) boundary; gU=gZ*A. Direct FP64 BF16 RNE floor independent.',
        'limits':['Retained actual narrow and duplicated-prefix synthetic wide only; no actual-wide capture.',
            'NumPy FP64 tanh/elementwise calculus is a high-precision reference, not an exact transcendental proof.',
            'Final native/candidate instruction ordering identity unproven; native BF16 bit mismatches are diagnostics.',
            'One warmed ABBA diagnostic under sharedhost; no controlled speed or wholemodel checkpoint/training attribution.'],
        'training_quality_qualified':False,'performance_qualified':False,'automatic_promotion':False,'framework_imports':0,'GPU_calls':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print(json.dumps({'dispatch_allowed':False,'GPU_calls':0,'framework_imports':0,'payload_reads':0}));return
    require(args.plan and args.output,'Declare root-admitted CPU plan/output');plan=read(args.plan)
    require(plan['dispatch_allowed'] is True and plan['default_off'] is False and plan['reader_sha256']==sha(__file__)
        and 1<=len(os.sched_getaffinity(0))<=2,'Bounded explicit source admission required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'CPU source pin changed')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('FP64 readout120s')));signal.alarm(120)
    global np
    import numpy as np
    result=analyze(plan);result['CPU']={'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'affinity':sorted(os.sched_getaffinity(0)),'framework_imports':0,'GPU_calls':0}
    require(result['CPU']['seconds']<=120 and result['CPU']['peak_RSS_bytes']<=2*2**30,'CPU resource budget failed')
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.alarm(0);print(json.dumps({'status':result['status'],'native':result['native_numerically_qualified_on_retained_cases'],
        'candidate':result['candidate_numerically_qualified_on_retained_cases'],'CPU':result['CPU']}))


if __name__=='__main__':main()
