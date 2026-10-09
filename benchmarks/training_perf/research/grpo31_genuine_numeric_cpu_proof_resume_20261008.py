"""Bounded observer/source/row-gate CPU proof; no actual framework or services."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import FunctionType,SimpleNamespace

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    import grpo31_genuine_numeric_resume_20261008 as current
    import single5090_capacity_numeric_v2 as prior
    import grpo31_genuine_supervisor_v4_resume_20261008 as supervisor
    import grpo31_genuine_supervisor_v3_resume_20261008 as old_supervisor
    import grpo31_genuine_episode_entry_v3_resume_20261008 as entry
    import grpo31_genuine_episode_entry_v2_resume_20261008 as old_entry
    import grpo31_genuine_authority_v2_resume_20261008 as authority
    import grpo31_genuine_authority_resume_20261008 as old_authority
    import grpo31_genuine_readout_v3_resume_20261008 as reader
    import grpo31_genuine_readout_v2_resume_20261008 as old_reader
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    def rejects(name,fn):
        try:fn()
        except ValueError:check(name,True)
        else:raise AssertionError(name)
    tree=copy.deepcopy(current._tree);counts=dict(counter=0,global_counter=0,count_limit=0,byte_guard=0,byte_accounting=0)
    for index,node in enumerate(tree.body):
        if isinstance(node,ast.Assign) and ast.unparse(node)=='_recorded_bytes = 0':del tree.body[index];counts['counter']+=1;break
    for node in tree.body:
        if not isinstance(node,ast.FunctionDef) or node.name!='record':continue
        for child in ast.walk(node):
            if isinstance(child,ast.Global) and child.names==['_sequence','_recorded_bytes']:
                child.names=['_sequence'];counts['global_counter']+=1
            if isinstance(child,ast.Compare) and ast.unparse(child)=='_sequence >= 131072':child.comparators[0].value=256;counts['count_limit']+=1
        for index in reversed(range(len(node.body))):
            statement=node.body[index]
            if isinstance(statement,ast.If) and ast.unparse(statement.test)=='_recorded_bytes + len(raw) > BYTE_LIMIT':del node.body[index];counts['byte_guard']+=1
            elif isinstance(statement,ast.AugAssign) and ast.unparse(statement)=='_recorded_bytes += len(raw)':del node.body[index];counts['byte_accounting']+=1
    check('five_exact_numeric_seams',counts==dict.fromkeys(counts,1))
    check('inverse_complete_numeric_AST_identical',ast.dump(tree,include_attributes=False)==ast.dump(prior._tree,include_attributes=False))
    check('new_numeric_ROOT_same_workspace',current.ROOT==prior.ROOT==HERE.parents[2])
    check('capacity_request_response_math_identical',ast.dump(next(n for n in current._tree.body if isinstance(n,ast.FunctionDef) and n.name=='request_body'))==
        ast.dump(next(n for n in prior._tree.body if isinstance(n,ast.FunctionDef) and n.name=='request_body')))
    state=dict(device=0,device_count=1,free=4*2**30,writes=[])
    cuda=SimpleNamespace(synchronize=lambda:None,current_device=lambda:state['device'],mem_get_info=lambda device:(state['free'],32*2**30),
        memory_allocated=lambda device:1024,memory_reserved=lambda device:2048,max_memory_allocated=lambda device:1024,
        max_memory_reserved=lambda device:2048,get_device_properties=lambda device:SimpleNamespace(uuid='test-uuid'),device_count=lambda:state['device_count'])
    fake_torch=SimpleNamespace(cuda=cuda)
    class Writer:
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def write(self,raw):state['writes'].append(raw)
        def flush(self):pass
    fake_os=SimpleNamespace(getpid=lambda:123,environ={'INVOCATION_ID':'test-epoch'},O_WRONLY=1,O_CREAT=2,O_APPEND=4,O_NOFOLLOW=8,
        open=lambda *args:0,fdopen=lambda *args:Writer())
    ns=dict(current.__dict__,os=fake_os,OUT=Path('/unused'),GPU=5,_sequence=0,_recorded_bytes=0)
    ns['record']=FunctionType(current.record.__code__,ns)
    ns['patch_runner']=FunctionType(current.patch_runner.__code__,ns)
    check('no_real_framework_import_before_fake', 'torch' not in sys.modules)
    sys.modules['torch']=fake_torch
    try:
        for sequence in (0,255,256,131071):
            ns['_sequence']=sequence;ns['_recorded_bytes']=0
            ns['record'](None,'execute_model')
            check('all_row_preservation_at_'+str(sequence),ns['_sequence']==sequence+1 and ns['_recorded_bytes']==len(state['writes'][-1])
                and json.loads(state['writes'][-1])['sequence']==sequence)
        ns['_sequence']=131072;rejects('new_count_limit_rejects',lambda:ns['record'](None,'execute_model'))
        for sequence in (0,256):
            ns['_sequence']=sequence;state['device']=1;rejects('wrong_device_rejects_'+str(sequence),lambda:ns['record'](None,'execute_model'));state['device']=0
            state['device_count']=2;rejects('multiple_devices_rejects_'+str(sequence),lambda:ns['record'](None,'execute_model'));state['device_count']=1
            state['free']=2*2**30-1;ns['_recorded_bytes']=0;rejects('reserve_rejects_'+str(sequence),lambda:ns['record'](None,'execute_model'));state['free']=4*2**30
        ns['_sequence']=256;ns['_recorded_bytes']=current.BYTE_LIMIT
        before=len(state['writes']);rejects('file_byte_limit_rejects_before_append',lambda:ns['record'](None,'execute_model'))
        check('file_rejection_writes_no_partial_row',len(state['writes'])==before)
        token=object();calls=[]
        class Runner:
            def execute_model(self,*args,**kwargs):calls.append((args,kwargs));return token
            load_model=initialize_kv_cache=capture_model=execute_model
        ns['patch_runner'](SimpleNamespace(GPUModelRunner=Runner));ns['_sequence']=256;ns['_recorded_bytes']=0
        returned=Runner().execute_model('same-input',flag=True)
        check('original_operation_single_call_same_args_and_result',returned is token and calls==[(('same-input',),dict(flag=True))])
    finally:del sys.modules['torch']
    st=copy.deepcopy(supervisor._tree)
    for node in ast.walk(st):
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            reverse={v:k for k,v in supervisor.REPLACEMENTS.items()}
            if node.value in reverse:node.value=reverse[node.value]
        if isinstance(node,ast.Import):
            for alias in node.names:
                alias.name={'grpo31_genuine_service_v2_resume_20261008':'grpo31_genuine_service_resume_20261008',
                    'grpo31_genuine_episode_entry_v3_resume_20261008':'grpo31_genuine_episode_entry_v2_resume_20261008'}.get(alias.name,alias.name)
    check('inverse_supervisor_all_lifetime_affinity_objective_AST_identical',ast.dump(st,include_attributes=False)==ast.dump(old_supervisor._tree,include_attributes=False))
    et=copy.deepcopy(entry._tree)
    for node in ast.walk(et):
        if isinstance(node,ast.Constant) and node.value=='grpo31_genuine_capture_v2_resume_20261008.py':node.value='grpo31_genuine_capture_resume_20261008.py'
        if isinstance(node,ast.Import):
            for alias in node.names:
                if alias.name=='grpo31_genuine_authority_v2_resume_20261008':alias.name='grpo31_genuine_authority_resume_20261008'
    check('inverse_episode_source_and_original_run_attempt_unchanged',ast.dump(et,include_attributes=False)==ast.dump(old_entry._tree,include_attributes=False))
    check('numeric_install_and_capacity_only_two_imports',authority.NUMERIC_SEAMS==2)
    at=copy.deepcopy(authority._tree)
    for node in ast.walk(at):
        if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-source-packet-v2.json':
            node.value='grpo31-genuine-episode-resume-20261008-source-packet-v1.json'
        if isinstance(node,ast.Import):
            for alias in node.names:
                if alias.name=='grpo31_genuine_numeric_resume_20261008':alias.name='single5090_capacity_numeric_v2'
    check('inverse_authority_core_native_thresholds_unchanged',ast.dump(at,include_attributes=False)==ast.dump(old_authority._tree,include_attributes=False))
    rt=copy.deepcopy(reader._tree);reverse={v:k for k,v in reader.REPLACEMENTS.items()}
    for node in ast.walk(rt):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in reverse:node.value=reverse[node.value]
        if isinstance(node,ast.Import):
            for alias in node.names:
                if alias.name=='grpo31_genuine_authority_v2_resume_20261008':alias.name='grpo31_genuine_authority_resume_20261008'
        if isinstance(node,ast.FunctionDef) and node.name=='assess':
            node.body=[statement for statement in node.body if not (isinstance(statement,ast.Assign) and ast.unparse(statement).startswith('numeric_memory = numeric_episode_gate('))]
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='dict':
            node.keywords=[k for k in node.keywords if k.arg!='episode_numeric_memory']
    check('inverse_readout_all_original_native_density_gates_identical',ast.dump(rt,include_attributes=False)==ast.dump(old_reader._tree,include_attributes=False))
    with tempfile.TemporaryDirectory() as temporary:
        path=Path(temporary);(path/'capacity').mkdir();owner=dict(invocation_id='test-epoch')
        bind=dict(acting=dict(artifact_root=str(path),workers=[dict(pid=123)],original_service_owner=owner))
        row=json.loads(state['writes'][0]);row.update(torch_device_uuid_diagnostic='test-uuid',phase='load_model')
        prefix=[row];(path/'capacity/numeric-memory-snapshot.json').write_text(json.dumps(prefix))
        memory=path/'numeric-memory-123.jsonl';second=dict(row,sequence=1,phase='execute_model')
        capacity=dict(min_peak_free_bound_bytes=4*2**30,actual_GPU_mapping=['GPU-test-uuid','123'])
        def write_rows(values):memory.write_text(''.join(json.dumps(v)+'\n' for v in values))
        write_rows([row,second]);result=reader.numeric_episode_gate(bind,capacity)
        check('complete_stream_prefix_and_new_rows_admitted',result['rows']==2 and result['every_row_PID_epoch_device_reserve_checked'])
        for key,value in [('resident_pid',124),('invocation_id','other'),('physical_gpu_index',0),('visible_cuda_device',1),
            ('reserve_bytes',0),('conservative_free_at_peak_reserved_bytes',2*2**30-1),('torch_device_uuid_diagnostic','other'),('sequence',3)]:
            write_rows([row,dict(second,**{key:value})]);rejects('stream_bad_'+key,lambda:reader.numeric_episode_gate(bind,capacity))
        write_rows([dict(row,allocated_bytes=99),second]);rejects('capacity_prefix_byte_values_changed',lambda:reader.numeric_episode_gate(bind,capacity))
        memory.write_bytes(b'');rejects('empty_stream_rejects',lambda:reader.numeric_episode_gate(bind,capacity))
    check('no_frameworks_or_GPU_services',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton')))
    report=dict(schema='grpo31_genuine_numeric_episode_CPU_proof_v1',status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),
        check_count=len(checks),checks=checks,record_limit=current.RECORD_LIMIT,byte_limit=current.BYTE_LIMIT,
        unchanged_native_math_and_2GiB_reserve=True,all_observation_rows_retained=True,
        source_sha256={str(Path(m.__file__)):sha(m.__file__) for m in (current,authority,supervisor,entry,reader)},
        proof_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        reused_affinity_lifetime_proof=dict(path=str(HERE/'grpo31-genuine-episode-resume-20261008-affinity-cpu-proof-v1.json'),sha256=sha(HERE/'grpo31-genuine-episode-resume-20261008-affinity-cpu-proof-v1.json')),
        CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,actual_framework_imports=0,service_launches=0,Docker_calls=0,actual_future_episode_payload_reads=0,
        scope='Source inverse and tiny fake-CPU runner/stream tests. Fake torch namespace only implements scalar device observations; no GPU/library/model execution. Count cap remains explicit fail-closed; it is an engineering allocation, not proof of maximum possible internal retries.')
    with (HERE/'grpo31-genuine-episode-resume-20261008-numeric-cpu-proof-v1.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),wall_seconds=report['wall_seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))


if __name__=='__main__':main()
