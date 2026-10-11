"""Small RAM metadata admission/alignment and actual bounded JSON I/O controls."""
from copy import deepcopy
from datetime import datetime,timezone
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
import contextlib

HERE=Path(__file__).resolve().parent
PREFIX='sft31-placement-replay-numerical-pair-readout-prep-resume-20261011-'

def require(ok,msg):
    if not ok:raise AssertionError(msg)

def rejected(fn):
    try:fn()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Expected metadata gate rejection')

def main():
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Author CPU44/empty CUDA')
    require(all(os.environ.get(n)=='1' for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s source proof cap')));signal.alarm(120)
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/sft_pair_metadata_sourceproof_only_20261011'
    began=time.monotonic();source_bytes=0
    path=HERE/(PREFIX+'reader-v1.py');raw=path.read_bytes();source_bytes+=len(raw)
    spec=importlib.util.spec_from_file_location('pair_metadata_source_reader',path)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    prep_path=HERE/(PREFIX+'preparation-v1.json');raw=prep_path.read_bytes();source_bytes+=len(raw);prep=json.loads(raw)
    for ref in prep['source_refs']:
        p=Path(ref['path']);require(p.stat().st_size==ref['bytes']<=2*2**20,'Pinned source/metadata cap');data=p.read_bytes();source_bytes+=len(data);require(hashlib.sha256(data).hexdigest()==ref['sha256'],'Current frozen source pin')
    require(source_bytes<=32*2**20,'Author source budget')
    batch=prep['contract']['original_corpus']['batches'][0];names=[f'layers.{i}.lora_A' for i in range(220)]
    actives={a:prep['queue_jobs_root']+'/'+prep['jobs'][a]+'/worker/candidate' for a in ('control','candidate')}
    records={a:[] for a in actives}
    for arm in records:
        for rank in range(6):
            group=dict(index=0,rank_order=list(range(6)),backend='synthetic_NCCL',orig_dtype='torch.bfloat16',incoming_dtypes=['torch.bfloat16']*220,reduce_dtype='torch.bfloat16',gradient_divide_factor=None,force_sum_reduction_for_comms=False,predivide_factor=None,postdivide_factor=None,reduce_scatter_op='RedOpType.AVG',all_reduce_op='RedOpType.AVG',all_reduce_group=None,all_reduce_grads=True,partial_reduce_output_absent=True,torch_version='source_fixture_only',CUDA_build_version='source_fixture_only',NCCL_version=[0,0,0],source_sha256=reader.COLLECTIVES_SHA,caller_source_sha256=reader.PARAM_GROUP_SHA,capture_stage=reader.STAGE)
            rows=[dict(name=n,group_index=0,shape=[6,2],stride=[2,1],dtype='torch.bfloat16',device='cuda:'+str(rank),source_data_ptr=i+1,source_storage_offset=0,source_version=0,clone_data_ptr=i+1001,clone_storage_offset=0,clone_shape=[6,2],clone_stride=[2,1],bytes=24,shard_dim=0,native_padded_copy_shape=[6,2],native_reduce_input_element_offset=12*i,native_reduce_output_element_offset=2*i,native_padded_input_numel=12,sharded_size=[1,2],sharded_stride=[2,1]) for i,n in enumerate(names)]
            records[arm].append(dict(schema='sft31_original_local_pre_reduction_capture_v1',arm=arm,rank=rank,original_example=deepcopy(batch['per_rank'][rank]) if arm=='control' else reader.selected(prep['contract']['policy'],0,rank),original_corpus_batch=deepcopy(batch),marker=[1,0,batch['sha256'],str(rank)*64,batch['global_target_tokens']],actual_productive_updates=1,parameter_names=names,parameter_count=220,payload=dict(path=actives[arm]+f'/rank{rank}.pre-reduction.safetensors',bytes=65536,sha256='a'*64),captured_tensor_bytes=5280,groups=[group],tensors=rows,clones_retained_through_quiescence_and_successful_export=True,productive_CPU_staging=False,export_after_original_Adam_and_final_sync=True,finite_qualified=False,numerical_qualified=False,performance_qualified=False,pilot_quality_qualified=False,training_quality_qualified=False,reduction_error_envelope=None,paired_comparison=None))
    report=reader.align(records,prep['contract'],actives)
    require(report['paired_gradient_count']==1320 and report['arrays_inspected'] is False and report['qualification']==reader.QUALIFICATION,'Metadata-only1320 valid pairs')
    require([(x['control_rank'],x['candidate_rank']) for x in report['example_joins']]==[(i,[1,2,5,0,3,4].index(i)) for i in range(6)],'Exact batch0 example permutation; same-rank pairing excluded')
    negatives=0
    mutations=[lambda x:x['candidate'][0]['marker'].__setitem__(3,'f'*64),lambda x:x['candidate'][0]['original_example'].__setitem__('original_example_index',0),lambda x:x['control'][0].__setitem__('actual_productive_updates',6),lambda x:x['candidate'][1].__setitem__('parameter_count',219),lambda x:x['control'][2]['tensors'][0].__setitem__('name',names[1]),lambda x:x['candidate'][3]['tensors'][0].__setitem__('native_reduce_input_element_offset',7),lambda x:x['control'][4]['tensors'][0].__setitem__('clone_data_ptr',1),lambda x:x['control'][5]['groups'][0].__setitem__('rank_order',[1,0,2,3,4,5]),lambda x:x['candidate'][0]['groups'][0].__setitem__('predivide_factor',float('nan')),lambda x:x['candidate'][1].__setitem__('numerical_qualified',True),lambda x:x['control'][3].__setitem__('productive_CPU_staging',True),lambda x:x['control'][0]['payload'].__setitem__('bytes',128*2**20+1),lambda x:x['candidate'][0]['payload'].__setitem__('sha256','g'*64),lambda x:x['candidate'][0]['tensors'][0].__setitem__('dtype','torch.float32')]
    for mutate in mutations:
        changed=deepcopy(records);mutate(changed);rejected(lambda:reader.align(changed,prep['contract'],actives));negatives+=1
    # Actual public admission function consumes only strict serialized RAM refs.
    files={}
    def put(path,record):
        data=json.dumps(record,allow_nan=False).encode();files[str(path)]=data;return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    class RAMMetadata:
        def __init__(self):self.reads=[]
        def read(self,ref):
            require(Path(ref['path']).suffix=='.json','No payload callbacks');data=files[ref['path']];require(len(data)==ref['bytes'] and hashlib.sha256(data).hexdigest()==ref['sha256'],'Strict serialized RAM SHA');self.reads.append(ref['path']);return json.loads(data)
    permit=dict(schema='sft31_original_local_gradient_pair_metadata_permit_v1',metadata_only=True,tensor_read_authorized=False,reader=dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()),preparation=dict(path=str(prep_path),bytes=prep_path.stat().st_size,sha256=hashlib.sha256(prep_path.read_bytes()).hexdigest()),cost=put('/RAM/cost.json',dict(approved=True,metadata_only=True,limits=prep['actual_metadata_limits'])),independent_review=put('/RAM/review.json',dict(source_review_passed=True,blockers=[],reader_sha256=hashlib.sha256(path.read_bytes()).hexdigest())),released_leases=put('/RAM/release.json',dict(schema='sft31_numerical_capture_pair_released_leases_v1',passed=True,GPUs=list(range(6)),GPU_UUIDs=prep['contract']['GPU_UUIDs'],leases_released=True,no_running_or_pending_GPU_jobs=True)),arms={})
    for arm in records:
        job=Path(actives[arm]).parent.parent;ap=deepcopy(prep['common_AP_fields']);ap.update(schema='sft31_root_admitted_numerical_capture_v1',job_label=prep['jobs'][arm],numerical_capture=dict(contract=prep['capture_contract']))
        command=['/absolute/python','/absolute/controller','--run','--plan','/absolute/ap.json','--output','{output}']
        mf=dict(label=ap['job_label'],gpus=list(range(6)),environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},diagnostic_timing=True,command=command)
        refs=dict(AP=put('/RAM/'+arm+'-AP.json',ap),MF=put('/RAM/'+arm+'-MF.json',mf),C0=put(job/'receipt.json',dict(label=ap['job_label'],exit_code=0,reason='completed',gpus=list(range(6)),command=[x.replace('{output}',str(job/'worker')) for x in command])))
        refs['actual_source_admission']=put('/RAM/'+arm+'-admission.json',dict(schema='sft31_root_numerical_capture_actual_admission_v1',passed=True,arm=arm,AP=refs['AP'],MF=refs['MF'],qualification=reader.QUALIFICATION))
        refs['capture_closure']=put(Path(actives[arm])/'all-rank-local-gradient-capture-closure.json',dict(passed=True,arm=arm,actual_productive_updates=1,parameter_count_per_rank=220,native_producer_payload_SHA_retained=True,independent_payload_SHA=False,array_comparison=False,payload_bytes=6*65536,numerical_qualified=False,finite_qualified=False,pilot_quality_qualified=False,performance_qualified=False,fit_qualified=False))
        refs['capture_metadata']=[put(Path(actives[arm])/f'rank{r}.pre-reduction.json',record) for r,record in enumerate(records[arm])];permit['arms'][arm]=refs
    admission=reader.admit(permit,prep,RAMMetadata());require(admission['metadata_alignment_passed'],'Actual admission/RAMalignment positive')
    changed=deepcopy(permit);changed['tensor_read_authorized']=True;rejected(lambda:reader.admit(changed,prep,RAMMetadata()));negatives+=1
    for source,key,value in [('C0','exit_code',1),('C0','reason','timeout'),('capture_closure','independent_payload_SHA',True),('actual_source_admission','passed',False)]:
        changed=deepcopy(permit);ref=changed['arms']['control'][source];saved_raw=files[ref['path']];record=json.loads(saved_raw);record[key]=value;changed['arms']['control'][source]=put(ref['path'],record)
        try:rejected(lambda:reader.admit(changed,prep,RAMMetadata()));negatives+=1
        finally:files[ref['path']]=saved_raw
    with tempfile.TemporaryDirectory(prefix='sft31-pair-metadata-proof-') as directory:
        target=Path(directory)/'metadata.json';data=b'{"fixture":true}';target.write_bytes(data);ref=dict(path=str(target),bytes=len(data),sha256=hashlib.sha256(data).hexdigest());meta=reader.Metadata();require(meta.read(ref)=={'fixture':True} and meta.read(ref)=={'fixture':True} and meta.bytes==len(data),'Actual bounded JSON one-read/hash cache')
        rejected(lambda:meta.read({**ref,'bytes':2*2**20+1}));negatives+=1
        rejected(lambda:meta.read({**ref,'sha256':'f'*64}));negatives+=1
        alias=Path(directory)/'alias.json';alias.symlink_to(target);rejected(lambda:meta.read({**ref,'path':str(alias)}));negatives+=1
        rejected(lambda:meta.read({**ref,'path':str(Path(directory)/'must-not-open.safetensors')}));negatives+=1
    # Exact rational RN bound derivation, not a pass threshold for current gradients.
    u=Fraction(1,256);eta=Fraction(1,2**133);z=Fraction(3,2);one=u*abs(z)+eta/2
    require(one>0 and (u*(abs(z)+abs(z))+eta)/(1-u)>2*one,'Conditional represented-output bound dominates two final roundings')
    require(prep['contract']['numerical_policy']['local_gradient_agreement_gate'] is None and prep['contract']['numerical_policy']['reduction_agreement_gate'] is None,'No outcome-selected/unjustified numerical threshold')
    saved=sys.argv
    try:
        sys.argv=[str(path)]
        with contextlib.redirect_stdout(io.StringIO()) as out:exec(compile(path.read_bytes(),str(path),'exec'),{'__file__':str(path),'__name__':'__main__'})
        require(json.loads(out.getvalue())['default_off'],'Physical default off ignores inherited run argv')
    finally:sys.argv=saved
    require(not set(sys.modules)&{'torch','triton','numpy','safetensors'},'No framework')
    result=dict(schema='sft31_pair_metadata_reader_source_proof_v1',source_review_passed=True,gates=dict(actual_1320_named_example_alignment=True,actual_root_metadata_admission_RAM=True,exact_frozen_source_pins=True,real_bounded_metadata_one_read_and_no_payload=True,predeclared_quantization_scope_and_missing_envelope=True,physical_default_off=True),negative_controls=negatives,source_metadata_bytes_read=source_bytes,elapsed_seconds=time.monotonic()-began,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,actual_arrays_inspected=False,actual_runtime_records_read=False,qualification=reader.QUALIFICATION,synthesized_names_shapes_and_runtime_not_actual=True)
    with (HERE/(PREFIX+'proof-v1.json')).open('x') as handle:json.dump(result,handle,indent=2);handle.write('\n')
    signal.alarm(0);print(json.dumps(result))
if __name__=='__main__':main()
