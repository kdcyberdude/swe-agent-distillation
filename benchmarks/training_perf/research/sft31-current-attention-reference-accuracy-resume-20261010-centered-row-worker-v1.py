"""Default-off two-row ordinary/centered FP32 VJP screen; all qualification held."""
import argparse
import ast
from decimal import Decimal, localcontext
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import threading
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-attention-reference-accuracy-resume-20261010-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'centered-row-preparation-v1.json')
AP=HERE/(PREFIX+'centered-row-admitted-plan-v1.json')
JOB='sft31_current_attention_centered_selected_rows_resume_20261010_v1'
QUALIFICATION={key:False for key in ('numerical','pilot','broader_quality','performance','hardware_limit')}


def require(ok,message):
    if not ok:raise ValueError(message)


def inherited_admission(module,source):
    nodes={n.name:ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    old="'sft31_current_attention_internal_FP32_delta_resume_20261010_v2'"
    body=nodes['admission'];require(body.count(old)==1,'Exact inherited output namespace seam')
    changed=body.replace(old,repr(JOB));require(changed.replace(repr(JOB),old)==body,'Whole inherited admission inverse')
    scope=dict(module.__dict__,ENTRY=ENTRY,PREP=PREP,AP=AP)
    exec(compile(nodes['queue_contract']+'\n\n'+changed,str(ENTRY)+':private_D_admission','exec'),scope)
    return scope['admission']


def admission(path,output,*,prepared_job=None):
    require(path==AP and output==ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/JOB/'worker' and not output.exists(),
            'Exact new centered-row AP/output namespace')
    prep,plan=(json.loads(p.read_text()) for p in (PREP,path))
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and all(plan[key]==value for key,value in prep.items() if key not in ('default_off','dispatch_allowed')),
            'Explicit immutable centered-row source/geometry/reference/cost admission')
    ref=plan['D_worker'];data=Path(ref['path']).read_bytes()
    require(len(data)==ref['bytes']<=4*2**20 and hashlib.sha256(data).hexdigest()==ref['sha256'],'Pinned stdlib D infrastructure')
    spec=importlib.util.spec_from_file_location('frozen_D_centered_row_infrastructure',ref['path'])
    D=importlib.util.module_from_spec(spec);exec(compile(data,ref['path'],'exec'),D.__dict__)
    plan,selected,meta,reference,budget=inherited_admission(D,data.decode())(path,output,prepared_job=prepared_job)
    closed=json.loads(D.small(plan['incoming_closure'],budget));incoming=json.loads(D.small(plan['incoming_result'],budget))
    require(closed['schema']=='root_native_internal_FP32_delta_runtime_closure_v2'
            and closed['status']=='CLOSED_INTERNAL_FP32_DELTA4_ACTUAL_NATIVE_REPEATS_CAPTURED_ROWS_EXACT_ACCURACY_HELD'
            and closed['closure_passed'] is True and closed['actual_CUDA_fixture_eligible'] is True
            and all(closed['gates'].values()) and not any(closed['qualification'].values())
            and closed['result']==plan['incoming_result'] and incoming['flags_restored'] is True
            and incoming['owned_allocator_cleanup_pass'] is True and not incoming['secondary_cleanup_errors']
            and not any(incoming['qualification'].values()) and incoming['full_native_calls']==4,
            'Actual internal FP32 incoming operands, captured rows and source/lease/cleanup closure')
    require(plan['row_ids']==[[0,1,989],[0,21,1298]] and plan['cost']['extracted_numeric_bytes']==4694016
            and meta['groups']==8 and meta['window'] is None and meta['scaling']==1.0 and meta['dropout']==0.0,
            'Exact two global causal GQA rows; no reference or workload change')
    return plan,D,selected,meta,reference,incoming,budget


def incoming_bytes(case):
    values=case['FP32_incoming_decimal'];require(len(values)==512,'Actual512-element incoming row')
    decimals=list(map(Decimal,values));require(all(value.is_finite() for value in decimals),'Finite retained FP32 incoming values')
    data=b''.join(struct.pack('<f',float(value)) for value in decimals)
    require(hashlib.sha256(data).hexdigest()==case['FP32_incoming_sha256'],'Exact retained FP32 dO represented bytes')
    return data


def row_math(torch,q,k,v,incoming,scale):
    require(q.dtype==k.dtype==v.dtype==incoming.dtype==torch.float32 and len(q)==len(incoming)==512
            and list(k.shape)==list(v.shape) and k.shape[1]==512 and k.shape[0]>=1,'Explicit FP32 row operands')
    if k.shape[0]==1:
        zero=torch.zeros_like(q)
        return zero,zero.clone(),{'pivot':0,'allowed_keys':1,'singleton_exact_zero':True,'P_sum_FP32':1.0}
    logits=k.matmul(q)*scale;P=torch.softmax(logits,dim=0)
    pivot=int(torch.nonzero(P==P.max(),as_tuple=False)[0,0].item())
    dP=v.matmul(incoming);u=(P*dP).sum(dtype=torch.float32)
    ordinary=(P*(dP-u)).matmul(k)*scale
    delta_v=v-v[pivot];delta_k=k-k[pivot]
    centered_dP=delta_v.matmul(incoming);weighted=P*centered_dP;t=weighted.sum(dtype=torch.float32)
    centered=(weighted.matmul(delta_k)-t*P.matmul(delta_k))*scale
    require(all(bool(torch.isfinite(x).all()) for x in (logits,P,dP,centered_dP,ordinary,centered)),
            'Finite ordinary/centered actual row arithmetic')
    probability_sum=float(P.sum(dtype=torch.float32).item())
    return ordinary,centered,{'pivot':pivot,'allowed_keys':int(k.shape[0]),'singleton_exact_zero':False,
        'P_sum_FP32':probability_sum,'P_sum_FP32_minus_one':probability_sum-1.0,'P_max_FP32':float(P[pivot].item()),
        'logits_and_P_shared':True,'logits_dtype':'FP32','probability_dtype':'FP32',
        'ordinary_delta_FP32':float(u.item()),'centered_t_FP32':float(t.item()),
        'reduction_order':'ATen FP32 GEMV/sum; TF32 disabled. New row cohort, not native SDPA intermediate replay.'}


def selections(meta,rows):
    require(meta['tensors']['Q']['shape']==meta['tensors']['gQ']['shape']==[1,32,1924,512]
            and meta['tensors']['K']['shape']==meta['tensors']['V']['shape']==[1,4,1924,512]
            and meta['tensors']['gO']['shape']==[1,1924,32,512],'Captured serialized global tensor geometry')
    result={}
    for index,(_,head,token) in enumerate(rows):
        kv=head//8;count=token+1
        for name in ('Q','gQ'):result[f'{index}.{name}']=(name,(head*1924+token)*1024,1024)
        result[f'{index}.gO']=('gO',(token*32+head)*1024,1024)
        for name in ('K','V'):result[f'{index}.{name}']=(name,kv*1924*1024,count*1024)
    require(sum(x[2] for x in result.values())==4694016,'Two rows and exact causal K/V prefixes only')
    return result


def run(path,output):
    began=time.monotonic();done=threading.Event();primary=None;torch=None;D=None;flags=initial=None;buffers=None
    threading.Thread(target=lambda:(done.wait(45) or os._exit(124)),daemon=True).start()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole centered row45s before hashes/imports')));signal.alarm(45)
    resource.setrlimit(resource.RLIMIT_FSIZE,(16*2**20,16*2**20))
    report={'status':'FAILED_CENTERED_ROW_SCREEN','qualification':QUALIFICATION,'cases':[],'secondary_cleanup_errors':[],
            'coordinate_gate':'UNKNOWN: original whole-component gQ RMS absent; selected-row RMS never substitutes.'}
    try:
        plan,D,selected,meta,reference,incoming,budget=admission(path,output)
        report['source_join']={'worker':{'path':str(ENTRY),'sha256':D.sha(ENTRY)},
            'PREP':{'path':str(PREP),'sha256':D.sha(PREP)},'AP':{'path':str(path),'sha256':D.sha(path)},
            'root_source_admission':plan['root_source_admission'],'internal_FP32_closure':plan['incoming_closure'],
            'internal_FP32_result':plan['incoming_result'],'selected_Decimal_result':plan['selected_result']}
        report['actual_argv']=sys.argv
        sys.path.insert(0,str(HERE));from e2b_actor_density_v1 import inherited_leases
        report['observed_lease_FDs']=inherited_leases((1,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES')==plan['GPU']['UUID'] and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None
                and len(os.sched_getaffinity(0))==1 and all(os.environ.get(key)=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),
                'GPU1 inherited lease/one CPU/math1 and unchanged replay environment')
        def host_guard():
            while not done.wait(.05):
                if int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')>4*2**30:os._exit(125)
        threading.Thread(target=host_guard,daemon=True).start()
        counter=selected.load_reader(plan['stage1_reader'],budget).Counter(283706000)
        buffers,ledger=selected.extract(plan['fixture'],{key:(value['shape'],'BF16') for key,value in meta['tensors'].items()},
            selections(meta,plan['row_ids']),counter,{key:value['represented_sha256'] for key,value in meta['tensors'].items()})
        require(counter.bytes==283706000 and ledger['selected_numeric_bytes']==4694016,'One complete fixture hash/selection pass')
        report['fixture_integrity_ledger']=ledger
        import torch
        import pynvml
        torch.set_num_threads(1);require(torch.version.git_version==plan['Torch_git'],'Pinned Torch build')
        props=torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-')==plan['GPU']['UUID'].lower().removeprefix('gpu-')
                and [props.major,props.minor]==[12,0],'Actual GPU1 SM120')
        flags=D.flag_state(torch);require(flags[:2]==(False,False),'Fresh default reduction policy; no strict fallback')
        report['actual_GPU_UUID']='GPU-'+str(props.uuid).removeprefix('GPU-');report['actual_capability']=[props.major,props.minor]
        report['Torch_git']=torch.version.git_version;report['initial_operation_flags']=list(flags)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        torch.cuda.set_per_process_memory_fraction(3*2**30/props.total_memory)
        initial=torch.cuda.memory_allocated();pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial=pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def gpu_guard():
            while not done.wait(.05):
                if torch.cuda.memory_allocated()>3*2**30 or pynvml.nvmlDeviceGetMemoryInfo(handle).used-board_initial>4*2**30:os._exit(125)
        threading.Thread(target=gpu_guard,daemon=True).start()
        report['operation_flags']=list(D.flag_state(torch));report['capture_CUBLAS']='unknown';report['replay_CUBLAS']=None
        with torch.no_grad():
            for index,row in enumerate(plan['row_ids']):
                observed=[case for case in incoming['cases'] if case['row_id']==row]
                require(len(observed)==2 and [x['repeat'] for x in observed]==[0,1]
                        and incoming_bytes(observed[0])==incoming_bytes(observed[1]),'Two exact retained internal-dO repeats')
                dO_bytes=incoming_bytes(observed[0]);higher=next(x for x in reference['rows'] if x['row_id']==row)
                target=list(map(Decimal,higher['precisions'][1]['gQ_decimal']))
                require(len(target)==512 and all(x.is_finite() for x in target) and any(target),'Retained nonzero finite512-coordinate Decimal120 row')
                def bf16(name):return torch.frombuffer(buffers[f'{index}.{name}'],dtype=torch.bfloat16)
                require(D.tensor_bytes(torch,bf16('gO').float())==dO_bytes,'Actual BF16 gO cast equals retained internal FP32 dO')
                require(hashlib.sha256(buffers[f'{index}.gQ']).hexdigest()==observed[0]['captured_gQ_sha256'],
                        'Fresh selected captured gQ reference identity')
                q=bf16('Q').float().cuda();k=bf16('K').reshape(-1,512).float().cuda();v=bf16('V').reshape(-1,512).float().cuda()
                dO=torch.frombuffer(bytearray(dO_bytes),dtype=torch.float32).cuda();digests=[]
                for repetition in range(2):
                    ordinary,centered,diagnostic=row_math(torch,q,k,v,dO,1.0);case={'row_id':row,'repeat':repetition,'incoming_FP32_sha256':observed[0]['FP32_incoming_sha256'],
                        'incoming_scope':'Actual internal FP32 dO from frozen D V2, exact fresh BF16 gO cast join.',
                        'diagnostics':diagnostic,'source_original_shapes_strides':{name:meta['tensors'][name] for name in ('Q','K','V','gO')},'outputs':{}}
                    for name,value in (('ordinary',ordinary),('centered',centered)):
                        data=D.tensor_bytes(torch,value);emitted=D.tensor_bytes(torch,value.to(torch.bfloat16))
                        metric=selected.compare(selected.fp32_decimal(data),target,120)
                        bf16_metric=selected.compare([selected.bf16_decimal(x) for x in selected.bf16_bits(emitted)],target,120)
                        case['outputs'][name]={'FP32_sha256':hashlib.sha256(data).hexdigest(),'FP32_bits_hex':[f'{x:08x}' for (x,) in struct.iter_unpack('<I',data)],
                            'BF16_emitted_sha256':hashlib.sha256(emitted).hexdigest(),'FP32_vs_Decimal120':metric,'BF16_emitted_vs_Decimal120':bf16_metric}
                    digests.append({name:value['FP32_sha256'] for name,value in case['outputs'].items()});report['cases'].append(case)
                    ordinary=centered=value=None
                require(digests[0]==digests[1],'Two exact repeats of each FP32 row implementation')
                single=row_math(torch,q,k[:1],v[:1],dO,1.0)
                require(single[2]['singleton_exact_zero'] and not bool(torch.count_nonzero(single[0])) and not bool(torch.count_nonzero(single[1])),
                        'Semantic one-key gQ theorem; no threshold or captured-native-zero waiver')
                q=k=v=dO=single=None
        bf16=None;buffers=None;report.update(status='CENTERED_SELECTED_ROW_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD',
            centered_two_row_FP32_0_01_screen_pass=all(case['outputs']['centered']['FP32_vs_Decimal120']['unchanged_0_01_row_failure_diagnostic'] is False for case in report['cases']),
            centered_two_row_BF16_0_01_screen_pass=all(case['outputs']['centered']['BF16_emitted_vs_Decimal120']['unchanged_0_01_row_failure_diagnostic'] is False for case in report['cases']),
            peak_allocator_bytes=torch.cuda.max_memory_allocated(),small_source_provenance_bytes=budget[0],singleton_scope='Synthetic one-key restriction only; old captured q0 failures/full gK/gV remain held.',
            scope='Two actual selected gQ rows only, shared new FP32 logits/P cohort. No native-intermediate identity, new reference, full-VJP, training, quality or speed qualification.')
    except BaseException as error:
        report['primary_error']=type(error).__name__+': '+str(error);error.__traceback__=error.__context__=error.__cause__=None;primary=error
    finally:
        def cleanup(stage,operation):
            try:return operation()
            except BaseException as error:report['secondary_cleanup_errors'].append(stage+': '+type(error).__name__+': '+str(error))
        if flags is not None:
            def restore():
                D.restore_flags(torch,flags)
                return True
            report['flags_restored']=cleanup('flags',restore) is True
        if torch is not None and cleanup('CUDA_initialized',torch.cuda.is_initialized) is True:
            buffers=q=k=v=dO=single=ordinary=centered=value=bf16=None;cleanup('gc',gc.collect)
            cleanup('CUDA_sync',torch.cuda.synchronize);cleanup('CUBLAS_workspace',torch._C._cuda_clearCublasWorkspaces);cleanup('empty_cache',torch.cuda.empty_cache)
            report['final_allocator_bytes']=cleanup('allocator',torch.cuda.memory_allocated)
            report['owned_allocator_cleanup_pass']=initial is not None and report['final_allocator_bytes']==initial
        report['whole_worker_seconds']=time.monotonic()-began
        try:
            output.mkdir(exist_ok=False);body=json.dumps(report,indent=2,allow_nan=False)+'\n';require(len(body.encode())<=2**20,'Report1MiB')
            (output/'centered-row.json').write_text(body)
        except BaseException as error:
            report['secondary_cleanup_errors'].append('report: '+type(error).__name__+': '+str(error))
            try:print(json.dumps({'primary_error':report.get('primary_error'),'secondary_cleanup_errors':report['secondary_cleanup_errors'],'receipt_written':False}),file=sys.stderr)
            except BaseException:pass
        done.set();signal.alarm(0)
    if primary is not None:raise primary from None
    require(not report['secondary_cleanup_errors'] and report.get('flags_restored') and report.get('owned_allocator_cleanup_pass'),'Strict flags/owned allocator cleanup')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_GPU_calls":0,"payload_bytes_read":0}')
    else:run(args.plan,args.output)
