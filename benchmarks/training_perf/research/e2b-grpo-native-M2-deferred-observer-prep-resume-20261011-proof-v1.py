"""Bounded passive source controls; no native tensor or actual record is read."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import types
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
OLD='e2b-grpo-original-K6-native-M2-prep-resume-20261011-'

def load(name):
    path=H/name;ns=dict(__name__='_source_only_passive',__file__=str(path))
    exec(compile(path.read_bytes(),str(path),'exec'),ns);return types.SimpleNamespace(**ns)

def reject(call):
    try:call()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Negative accepted')

def passive_controls(provider,controller,rows):
    class Generator:
        def __init__(self,seed):self.seed=seed
        def initial_seed(self):return self.seed
        def get_state(self):raise AssertionError('Forbidden generator state observer')
        def get_offset(self):raise AssertionError('Forbidden generator offset observer')
    class OpaqueTensor:
        def __getattribute__(self,name):raise AssertionError('Forbidden tensor observation '+name)
        def __bool__(self):raise AssertionError('Forbidden tensor bool')
        def __getitem__(self,index):raise AssertionError('Forbidden tensor index')
    runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(),requests={},sampler=types.SimpleNamespace(),use_async_scheduling=False)
    specs=controller.specs(rows,'/original/adapter');meta=types.SimpleNamespace(generators={})
    for spec,row in zip(specs,rows):
        internal=spec['external_request_id']+'-01234567'
        runner.requests[internal]=types.SimpleNamespace(req_id=internal,prompt_token_ids=row['prompt_ids'],num_tokens=1303,
            sampling_params=types.SimpleNamespace(seed=spec['seed']),generator=Generator(spec['seed']),
            lora_request=types.SimpleNamespace(lora_int_id=1,lora_name=controller.original().MODEL,lora_path='/original/adapter'))
    def set_rows(indices,discard=False):
        ids=[specs[i]['external_request_id']+'-01234567' for i in indices]
        runner.input_batch.req_ids=ids;runner.input_batch.num_reqs=len(ids);runner.input_batch.req_id_to_index={name:i for i,name in enumerate(ids)}
        runner.input_batch.num_computed_tokens_cpu=[0 if discard else 1302]*len(ids)
        runner.optimistic_seq_lens_cpu=[1000 if discard else 1303]*len(ids)
        runner.discard_request_mask=types.SimpleNamespace(np=[discard]*len(ids))
        meta.generators={i:runner.requests[name].generator for i,name in enumerate(ids)}
    returned=object();native_calls=[]
    def native(logits,metadata,*args):native_calls.append(1);return returned
    runner.sampler.forward=native;actor=provider.build_extension(object)();actor.model_runner=runner
    actor.vllm_config=types.SimpleNamespace(use_v2_model_runner=False,speculative_config=None,model_config=types.SimpleNamespace(enforce_eager=True))
    actor.e2b_begin_m2_distribution_witness(specs)
    set_rows([0,1],True);assert runner.sampler.forward(OpaqueTensor(),meta) is returned
    set_rows([0,1]);assert runner.sampler.forward(OpaqueTensor(),meta) is returned
    set_rows([1]);assert runner.sampler.forward(OpaqueTensor(),meta) is returned
    witness=actor.e2b_take_m2_distribution_witness([r['external_request_id'] for r in specs])
    assert runner.sampler.forward is native and native_calls==[1,1,1]
    assert [r['committed_sample_calls'] for r in witness['requests']]==[1,2] and [r['discarded_prefill_calls'] for r in witness['requests']]==[1,1]
    assert witness['actual_simultaneous_committed_decode'] and witness['full_vocabulary_D2H_bytes']==0
    responses=[];terminals=[]
    for row,req in zip(rows,witness['requests']):
        ids=[11]*req['committed_sample_calls'];scores=[dict(token='token_id:11',logprob=-.5)]*len(ids)
        responses.append(dict(model=controller.original().MODEL,id=req['external_request_id'],prompt_token_ids=row['prompt_ids'],
            choices=[dict(token_ids=ids,logprobs=dict(content=scores),finish_reason='stop',stop_reason=None,message={})],
            usage=dict(prompt_tokens=1302,completion_tokens=len(ids),total_tokens=1302+len(ids))))
        terminals.append(dict(kind='e2b_actual_engine_terminal_v1',finished=True,model=controller.original().MODEL,request_id=req['external_request_id'],
            engine_request_id=req['external_request_id'],choice_index=0,prompt_token_ids=row['prompt_ids'],token_ids=ids,finish_reason='stop',stop_reason=None))
    assert controller.verify(witness,rows,responses,terminals,os.getpid())['native_M2_progress_screen_passed']
    negatives=[]
    for name,mutation in [('seed',lambda w:w['requests'][1].update(seed=731731)),('commits',lambda w:w['requests'][0].update(committed_sample_calls=9)),
        ('D2H',lambda w:w.update(full_vocabulary_D2H_bytes=4)),('foreign',lambda w:w['calls'][0]['rows'][0].update(request_id='foreign')),
        ('restored',lambda w:w.update(restored=False))]:
        changed=copy.deepcopy(witness);mutation(changed);reject(lambda:controller.verify(changed,rows,responses,terminals,os.getpid()));negatives.append(name)
    def failed(*args):raise RuntimeError('Native failure')
    runner.sampler.forward=failed;actor.e2b_begin_m2_distribution_witness(specs);set_rows([0,1])
    try:runner.sampler.forward(OpaqueTensor(),meta)
    except RuntimeError:pass
    else:raise AssertionError('Native failure missing')
    failed_witness=actor.e2b_take_m2_distribution_witness([r['external_request_id'] for r in specs])
    assert failed_witness['native_failure'] and runner.sampler.forward is failed
    return negatives

def diagnostic_fixture(controller,rows):
    # Reuse the frozen original strict host/neutral fixture; expose its local RAM
    # dictionaries only. Its observe_step collaborator is explicit, not GPU math.
    path=H/(OLD+'proof-v1.py');text=path.read_text();tree=ast.parse(text)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='provider_controls')
    assert isinstance(node.body[-1],ast.Return)
    node.body[-1]=ast.parse('return negatives, locals()').body[0]
    namespace=dict(ast=ast,copy=copy,hashlib=hashlib,json=json,os=os,Path=Path,types=types,reject=reject)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path)+':RAM-locals-only','exec'),namespace)
    provider=load(OLD+'provider-v1.py');old_controller=load(OLD+'controller-v1.py')
    _,local=namespace['provider_controls'](provider,old_controller,rows)
    record=dict(schema='e2b_original_K6_native_M2_request_readout_v1',decision=dict(two_original_requests_completed=True,native_M2_progress_screen_passed=True),
        observer_overhead_included=True,witness=local['witness'],HTTP=local['parsed'],native_terminals=local['terminals'])
    path=H/(OLD+'preparation-v1.json');raw=path.read_bytes()
    reference=dict(path=str(H/(P+'RAM-diagnostic-qualification.json')),bytes=1000,sha256='a'*64)
    qualification=dict(schema='e2b_original_K6_native_M2_root_diagnostic_qualification_v1',passed=True,source_review_passed=True,
        C0_exit_code=0,leases_released=True,owned_cleanup_complete=True,original_request_pair_only=True,native_q_RNG_commit_validation_passed=True,
        actual_M2_progress_passed=True,native_sampler_arithmetic_changed=False,B1_fusion_installed=False,
        source_preparation=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),provider_sha256=provider.OLD_SHA if hasattr(provider,'OLD_SHA') else
            '2bd2086dfd979dcea74ba1d4695dd3cf297d2d65d08bdc534f5db108c56d0d75',
        request_readout=dict(path=str(H/(P+'RAM-original-requests.json')),bytes=10000,sha256='b'*64))
    assert controller.diagnostic_gate(qualification,reference,record)
    negatives=[]
    for field,value in [('C0_exit_code',1),('leases_released',False),('owned_cleanup_complete',False),('actual_M2_progress_passed',False),
        ('source_review_passed',False),('B1_fusion_installed',True)]:
        changed=copy.deepcopy(qualification);changed[field]=value
        reject(lambda:controller.diagnostic_gate(changed,reference,record));negatives.append('diagnostic_'+field)
    return qualification,reference,record,negatives

def check():
    started=time.monotonic();accounting=dict(bytes=0,opens=0,max_file_bytes=0)
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0]));mode=args[1]
        if mode is not None and any(flag in mode for flag in ('w','a','+','x')):
            assert path==H/(P+'proof-v1.json');return
        if not path.is_absolute():path=Path.cwd()/path
        if path.is_relative_to(H.parents[2]):
            assert path.suffix in ('.py','.json','.md') and not path.is_relative_to(H.parents[2]/'models')
            size=path.stat().st_size;assert size<=2**21 if path.suffix=='.json' else size<=2**24
            accounting['bytes']+=size;accounting['opens']+=1;accounting['max_file_bytes']=max(accounting['max_file_bytes'],size)
            assert accounting['bytes']<=64*2**20
    sys.addaudithook(audit)
    provider=load(P+'provider-v1.py');controller=load(P+'controller-v1.py');worker=load(P+'worker-v1.py');assembly=load(P+'assemble-v1.py');prepare=load(P+'prepare-v1.py')
    rows=controller.operands();negatives=passive_controls(provider,controller,rows)
    qualifier,reference,record,more=diagnostic_fixture(controller,rows);negatives+=more
    code,original,seams=worker.source();assert len(seams)==5;compile(code,'exact-passive-worker','exec')
    helper,original_helper,helper_seams=assembly.source();assert len(helper_seams)==7;compile(helper,'exact-passive-helper','exec')
    prep=prepare.build();dispatch=dict(request_schedule='concurrent',diagnostic_prerequisite=reference)
    changed=assembly.passive_template(prep,dispatch,dict(diagnostic_qualification=qualifier,diagnostic_readout=record))
    assert changed['source_sha256']==prep['source_sha256'] and prep['root_plan_skeleton']['diagnostic_prerequisite'] is None
    assert changed['root_plan_skeleton']['diagnostic_prerequisite']==changed['current_root_authority_skeleton']['native_M2_diagnostic_prerequisite']==reference
    results=[]
    def http(path,body,timeout):results.append(body['seed']);return body,None,200
    bodies=[json.loads(row['request_utf8']) for row in rows]
    assert [v[0] for v in worker.schedule(dict(request_schedule='serial'),http,bodies)]==bodies and results==[731731,731732]
    results.clear();assert [v[0] for v in worker.schedule(dict(request_schedule='concurrent'),http,bodies)]==bodies and sorted(results)==[731731,731732]
    reject(lambda:worker.schedule(dict(request_schedule='other'),http,bodies));negatives.append('schedule')
    old=sys.argv;sys.argv=['default-off']
    try:
        for suffix in ('worker-v1.py','assemble-v1.py','provider-v1.py','controller-v1.py','runtime-v1.py'):
            path=H/(P+suffix);exec(compile(path.read_bytes(),str(path),'exec'),dict(__name__='__main__',__file__=str(path),print=lambda *a,**k:None))
    finally:sys.argv=old
    assert 'torch' not in sys.modules and 'vllm' not in sys.modules
    return dict(schema='e2b_native_M2_passive_observer_source_proof_v1',passed=True,source_review_passed=True,blockers=[],source_count=prep['source_count'],
        gates=['Opaque tensor rejects every observer access; native result returned identical; one native call per batch',
            'Host request/generator identity/row movement/discard mapping exact; no state/offset read or RNG draw',
            'Native failed-forward take restores original callback; report remains failed',
            'Original compact parse_chat q/token/terminal contract after quiescence; strict passive counts/source ledger',
            'Actual original diagnostic verifier plus root C0/cleanup/source prerequisite controls using hypothetical RAM records',
            'Whole M2 worker and root constructor inverses; native math, async-copy, rewind, lease/header/resource/stop bodies retained',
            'Exact one-time serial/concurrent original body schedules and diagnostic ref authority binding',
            'Five physical default-off entries, no Torch/vllm/network/actor actions'],negative_controls=negatives,
        reused_original_source_proof=dict(path=str(H/(OLD+'proof-v1.json')),sha256='dfc2788883566dda9f71e9a96b85a5c2661174d1bdc5f669b23edaba8fd9e94f'),
        synthetic_scope='Strict host metadata and hypothetical closed diagnostic; no GPU numeric qualification or actual diagnostic read',
        source_metadata_read_accounting=accounting,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        actual_GPU_framework_HTTP_service_lease_queue_actions=0,actual_tensor_model_header_DSO_trace_archive_bytes=0,
        actual_diagnostic_qualification_runtime_fit_numerics_quality_performance_held=True)

if __name__=='__main__':
    result=check()
    with (H/(P+'proof-v1.json')).open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=result['passed'],gates=len(result['gates']),negative_controls=len(result['negative_controls']),source_count=result['source_count'])))
