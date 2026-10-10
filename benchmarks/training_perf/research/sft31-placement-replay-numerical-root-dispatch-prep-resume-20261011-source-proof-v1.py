"""Exact create-only helper/real capture admission and native prelock RAM controls."""
import ast
import builtins
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType,SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'
RealPath=Path

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def rejected(callback):
    try:callback()
    except (ValueError,AssertionError):return
    raise AssertionError('Expected fail-closed negative')

class RAMPath:
    def __init__(self,path,files):self.path,self.files=RealPath(path),files
    def __str__(self):return str(self.path)
    def __fspath__(self):return str(self.path)
    def __eq__(self,other):return str(self)==str(other)
    def __hash__(self):return hash(str(self))
    def resolve(self):return self
    def is_absolute(self):return self.path.is_absolute()
    def is_relative_to(self,path):return self.path.is_relative_to(path)
    def is_symlink(self):return False
    def exists(self):return str(self) in self.files
    def stat(self):return NS(st_size=len(self.files[str(self)]))
    def read_bytes(self):return self.files[str(self)]
    def read_text(self):return self.read_bytes().decode()

def fixture(helper,worker,prep,arm):
    files={}
    def put(path,record):
        raw=(json.dumps(record,indent=2)+'\n').encode();files[str(path)]=raw
        return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    prep_raw=RealPath(worker.PREP).read_bytes();files[str(worker.PREP)]=prep_raw
    base_ref=prep['arms'][arm]['AP'];base_raw=RealPath(base_ref['path']).read_bytes()
    files[base_ref['path']]=base_raw;earned=json.loads(base_raw)
    files['/proc/sys/kernel/random/boot_id']=b'RAM-only-current-boot\n'
    authority=dict(schema='sft31_root_numerical_capture_current_authority_v1',passed=True,
        GPU_UUIDs=earned['GPU_UUIDs'],GPUs=list(range(6)),exclusive_six_GPU=True,
        no_competing_GPU_work=True,unresolved_ownership=False,CPU_threads=24,worker_threads=4,
        checkpoint_identity=earned['checkpoint_identity'],boot_id='RAM-only-current-boot',
        created_utc=datetime.now(timezone.utc).isoformat())
    review=dict(source_review_passed=True,blockers=[],all_qualification_held=True,
        reviewed_source_sha256=deepcopy(prep['source_sha256']))
    cost=dict(schema='sft31_root_numerical_capture_cost_v1',approved=True,limits=worker.COST)
    refs={name:put(HERE/('RAM-'+arm+'-'+name+'.json'),record) for name,record in
        [('root_source_review',review),('root_cost',cost),('current_authority',authority)]}
    inputs_path=HERE/('RAM-root-numerical-inputs-'+arm+'.json')
    put(inputs_path,dict(schema='sft31_root_numerical_dispatch_inputs_v1',arm=arm,refs=refs))
    digests={**prep['source_sha256'],base_ref['path']:base_ref['sha256']}
    def path_factory(path):return RAMPath(path,files) if str(path) in files or str(path) in [str(v) for v in worker.APS.values()] else RealPath(path)
    def digest(path):
        if str(path) in files:return hashlib.sha256(files[str(path)]).hexdigest()
        assert str(path) in digests,'Undeclared hash collaborator '+str(path)
        return digests[str(path)]
    calls={'historical_native_admission':0,'MF_validate':0,'prelock':0}
    def inherited_admission(path):
        assert str(path)==base_ref['path'];calls['historical_native_admission']+=1;return deepcopy(earned)
    native=NS(admission=inherited_admission)
    original_load=worker.load
    worker.__dict__.update(Path=path_factory,sha=digest)
    worker.load=lambda path,name:native if str(path)==prep['arms'][arm]['worker']['path'] else original_load(path,name)
    outputs=[]
    def write(path,record):
        assert str(path) not in files,'Create-only fixture'
        put(path,record);outputs.append(str(path))
    queue_source=(HERE.parent/'gpu_queue.py').read_text()
    validate_node=next(n for n in ast.parse(queue_source).body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    scope=dict(Path=path_factory,math=math,sys=sys,ROOT=ROOT,SCRIPTS=HERE.parent,sha=digest)
    exec(compile(ast.Module(body=[validate_node],type_ignores=[]),str(HERE.parent/'gpu_queue.py')+':actual_validate_RAM','exec'),scope)
    def validate(job):calls['MF_validate']+=1;return scope['validate'](job)
    helper.__dict__.update(Path=path_factory,write=write)
    helper.load=lambda path,name:worker if str(path)==str(HERE/(PREFIX+'worker-v1.py')) else NS(validate=validate)
    def run():
        saved=sys.argv
        try:sys.argv=[str(helper.ENTRY),'--run','--arm',arm,'--inputs',str(inputs_path)];helper.main()
        finally:sys.argv=saved
    return NS(run=run,files=files,put=put,refs=refs,review=review,earned=earned,native=native,
        outputs=outputs,calls=calls,digest=digest,path_factory=path_factory,inputs_path=inputs_path)

def prelock(controller,worker,prep,arm,fx):
    ref=prep['arms'][arm]['controller'];base=load(ref['path'],'real_native_controller_'+arm)
    assert hashlib.sha256(RealPath(ref['path']).read_bytes()).hexdigest()==ref['sha256']
    plan=json.loads(fx.files[str(worker.APS[arm])])
    native,seams=controller.compose(arm,plan,fx.earned,base,worker)
    assert worker.ENTRY.name in seams['controller'] and 'adapters.full.safetensors' not in seams['controller']
    assert "n == 1 if plan['sustained_runtime']['mode'] == 'integration'" in seams['verifier']
    if arm=='candidate':
        assert "len(report['rows'])==2" in seams['selected_lengths']
        assert 'worker.cache_counts(6)' in seams['verify_cache'] and 'n==1' in seams['verify_cache']
    class StopPrelock(Exception):pass
    def leases(lab,uuids):
        assert uuids==plan['GPU_UUIDs'];fx.calls['prelock']+=1;raise StopPrelock()
    lifetime=NS(UUIDS=plan['GPU_UUIDs'],inherited_leases=leases)
    modules={'pm_sft_controller_v1':lifetime,'gpu_queue':NS(LAB=RealPath('/RAM-only-lab'),sample=lambda *a:(_ for _ in ()).throw(AssertionError('No sensing'))),
        'energy':NS(BoardEnergy=lambda *a:(_ for _ in ()).throw(AssertionError('No board/GPU action')))}
    def imported(name,globals=None,locals=None,fromlist=(),level=0):
        assert name in modules,'Only strict metadata imports';return modules[name]
    scope={**native.__globals__,'os':NS(environ={'CUDA_VISIBLE_DEVICES':','.join(plan['GPU_UUIDs'])},sched_getaffinity=lambda pid:set(range(24))),
        '__builtins__':{**vars(builtins),'__import__':imported}}
    # Resource affinity alone is mocked; the exact function/admission/prelock body remains.
    scope['admission']=lambda path:worker.admission(path,prep,fx.native)[1]
    entered=FunctionType(native.__code__,scope,'actual_native_controller_prelock')
    try:entered(RealPath('/RAM-only-unused-output'))
    except StopPrelock:pass
    else:raise AssertionError('Actual prelock sentinel required')
    assert fx.calls['prelock']==1
    terminal_controls(controller,base,plan,arm)
    return seams

def terminal_controls(controller,base,plan,arm):
    # Newly added controller metadata checks run on six tiny RAM records; payloads are stat-only.
    active=RealPath('/RAM-only-gradient-capture')
    batch=plan['original_corpus']['batches'][0];names=[f'layer{i}.lora_A' for i in range(220)]
    files={};sizes={};writes=[]
    class TerminalPath:
        def __init__(self,path):self.path=RealPath(path)
        def __str__(self):return str(self.path)
        def __truediv__(self,value):return TerminalPath(self.path/value)
        def is_symlink(self):return False
        def is_file(self):return str(self) in sizes
        def stat(self):return NS(st_size=sizes[str(self)])
    for rank in range(6):
        tensors=[dict(name=name,group_index=0,shape=[1],clone_shape=[1],stride=[1],clone_stride=[1],
            bytes=4,dtype='torch.float32',device=f'cuda:{rank}',source_data_ptr=1000+i,
            clone_data_ptr=2000+i,source_storage_offset=0,source_version=1,clone_storage_offset=0,
            shard_dim=0,native_padded_copy_shape=[6],native_reduce_input_element_offset=i*6,
            native_reduce_output_element_offset=i,native_padded_input_numel=6,sharded_size=[1],
            sharded_stride=[1]) for i,name in enumerate(names)]
        group=dict(index=0,rank_order=list(range(6)),backend='nccl',orig_dtype='torch.float32',
            incoming_dtypes=['torch.float32']*220,reduce_dtype='torch.float32',gradient_divide_factor=None,
            force_sum_reduction_for_comms=False,predivide_factor=None,postdivide_factor=None,
            reduce_scatter_op='RedOpType.AVG',all_reduce_op='RedOpType.AVG',all_reduce_group=None,
            all_reduce_grads=True,partial_reduce_output_absent=True,torch_version='source-fixture',
            CUDA_build_version='source-fixture',NCCL_version=[2,0,0],
            source_sha256='47a1eb2da6636cec4a59d5ca4edf3fa4c60f2b974e3be0d2474e05895e1ebc6c',
            caller_source_sha256='352b8369138d5947dbb968c23db867ecdb1aac808ff7c7d21a529d80414c474d',
            capture_stage='incoming unsharded_grads before native reshuffle/copy/cast/clear/predivide')
        payload=active/f'rank{rank}.pre-reduction.safetensors';meta=active/f'rank{rank}.pre-reduction.json'
        example=(base.worker._placement.witness(base.worker._placement.prior.load_policy(),0,rank)
            if arm=='candidate' else batch['per_rank'][rank])
        record=dict(schema='sft31_original_local_pre_reduction_capture_v1',arm=arm,rank=rank,
            actual_productive_updates=1,original_example=example,original_corpus_batch=batch,
            marker=[1,0,batch['sha256'],'a'*64,batch['global_target_tokens']],parameter_count=220,
            parameter_names=names,tensors=tensors,groups=[group],captured_tensor_bytes=880,
            payload=dict(path=str(payload),bytes=65536+880,sha256='b'*64),
            productive_CPU_staging=False,clones_retained_through_quiescence_and_successful_export=True,
            export_after_original_Adam_and_final_sync=True,finite_qualified=False,numerical_qualified=False,
            performance_qualified=False,pilot_quality_qualified=False,training_quality_qualified=False,
            reduction_error_envelope=None,paired_comparison=None)
        files[str(meta)]=record;sizes[str(meta)]=len(json.dumps(record).encode());sizes[str(payload)]=65536+880
    old_read,old_write=base.worker.read,base.worker.write
    base.worker.read=lambda path:deepcopy(files[str(path)])
    base.worker.write=lambda path,value:writes.append((str(path),value))
    try:
        controller.verify_captures(TerminalPath(active),plan,arm,base)
        assert len(writes)==1 and writes[0][1]['array_comparison'] is False
        first=str(active/'rank0.pre-reduction.json');original=deepcopy(files[first])
        probes=[lambda r:r.update(rank=1),lambda r:r.update(actual_productive_updates=6),
            lambda r:r['groups'][0].pop('reduce_dtype'),lambda r:r['tensors'][0].update(clone_shape=[2]),
            lambda r:r.update(captured_tensor_bytes=879),lambda r:r.update(numerical_qualified=True)]
        for probe in probes:
            files[first]=deepcopy(original);probe(files[first]);before=len(writes)
            try:controller.verify_captures(TerminalPath(active),plan,arm,base)
            except (ValueError,KeyError):pass
            else:raise AssertionError('Corrupt terminal metadata must reject')
            assert len(writes)==before
        files[first]=original
    finally:base.worker.read,base.worker.write=old_read,old_write

def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(name)=='1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/numerical-root-dispatch-proof-source-only'
    began=time.monotonic();read_bytes=0
    def audit(event,args):
        nonlocal read_bytes
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=RealPath(os.fsdecode(args[0]));mode=args[1]
            if isinstance(mode,str) and any(v in mode for v in ('w','a','x','+')):
                assert path==HERE/(PREFIX+'source-proof-v1.json'),'Proof writes only its declared own output'
            if isinstance(mode,str) and not any(v in mode for v in ('w','a','x','+')) and path.is_file():
                assert path.suffix not in ('.so','.safetensors','.bin');size=path.stat().st_size
                assert size<=16*2**20 and read_bytes+size<=32*2**20;read_bytes+=size
    sys.addaudithook(audit)
    helper=load(HERE/(PREFIX+'assemble-v1.py'),'actual_root_numerical_assembly')
    controller=load(HERE/(PREFIX+'controller-v1.py'),'actual_root_numerical_controller')
    prep=json.loads((HERE/(PREFIX+'preparation-v1.json')).read_text())
    saved_argv=sys.argv
    try:
        for path in [helper.ENTRY,controller.ENTRY,HERE/(PREFIX+'worker-v1.py')]:
            sys.argv=[str(path)];exec(compile(path.read_text(),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
    finally:sys.argv=saved_argv
    results={};negative=0
    for arm in ('control','candidate'):
        worker=load(HERE/(PREFIX+'worker-v1.py'),'actual_capture_root_binding_'+arm)
        fx=fixture(helper,worker,prep,arm);fx.run()
        ap=worker.APS[arm];plan=json.loads(fx.files[str(ap)])
        assert fx.calls['MF_validate']==1 and len(fx.outputs)==3
        seams=prelock(controller,worker,prep,arm,fx)
        negative+=6
        original=deepcopy(plan)
        for key in ('original_corpus','checkpoint_identity','worker_arguments_by_arm'):
            bad=deepcopy(original);bad[key]={'corrupt':True};fx.put(ap,bad)
            rejected(lambda:worker.admission(ap,prep,fx.native));negative+=1
        fx.put(ap,original)
        rejected(fx.run);negative+=1
        results[arm]=dict(source_count=len(plan['source_sha256']),helper_main=True,
            actual_capture_admission=True,original_queue_validate=True,actual_native_controller_prelock=True,
            root_refs_issued_RAM_only=True,affinity_24_is_RAM_resource_collaborator=True,
            original_controller_source_SHA=prep['arms'][arm]['controller']['sha256'],
            rendered_controller_SHA=hashlib.sha256(seams['controller'].encode()).hexdigest())
        results[arm]['six_rank220_terminal_metadata_positive_and_6_negatives']=True
    # Ten published-map omissions fail before constructing any AP/MF.
    missing_paths=list(prep['mandatory_provider_paths'])
    for missing in missing_paths:
        worker=load(HERE/(PREFIX+'worker-v1.py'),'missing_provider_binding')
        fx=fixture(helper,worker,prep,'candidate');fx.review['reviewed_source_sha256'].pop(missing)
        fx.refs['root_source_review']=fx.put(fx.refs['root_source_review']['path'],fx.review)
        fx.put(fx.inputs_path,dict(schema='sft31_root_numerical_dispatch_inputs_v1',arm='candidate',refs=fx.refs))
        rejected(fx.run);assert not fx.outputs and fx.calls['MF_validate']==0;negative+=1
    assert not any(name in sys.modules for name in ('torch','numpy','triton','safetensors'))
    record=dict(schema='sft31_root_numerical_dispatch_source_proof_v1',passed=True,CPU=44,CUDA_VISIBLE_DEVICES='',math_threads=1,
        seconds=time.monotonic()-began,source_metadata_bytes=read_bytes,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gates=dict(physical_default_off=True,whole_capture_V2_root_identity_inverse=True,create_only_helper_actual_main=True,
            same_published_map_before_AP=True,real_capture_admission=True,original_queue_manifest_validator=True,
            actual_native_controller_prelock_both_arms=True,one_Adam_and_selected_cache_source_inverses=True,
            all_six_220_terminal_metadata_and_12_corrupt_records=True,
            no_GPU_framework_payload_or_live_lock_action=True),negative_controls=negative,per_arm=results,
        collaborator_scope='Frozen historical admission is an exact declared-AP metadata collaborator; source SHA uses declared frozen digest map and real serialized RAM hashes. Actual source rehash/current ownership/lease lock remain root gates. CPU24 affinity is RAM-only.',
        qualification=prep['qualification'],actual_root_admission=False,actual_capture=False,holds=prep['holds'])
    target=HERE/(PREFIX+'source-proof-v1.json');assert not target.exists();target.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'passed':True,'gates':len(record['gates']),'negative_controls':negative,'read_bytes':read_bytes,'seconds':record['seconds']}))

if __name__=='__main__':main()
