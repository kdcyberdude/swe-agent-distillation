"""Focused stdlib RAM controls; native GPU density math is retained, not executed."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
import types

H=Path(__file__).resolve().parent
P='e2b-grpo-original-K6-native-M2-prep-resume-20261011-'

def load(suffix):
    path=H/(P+suffix);ns=dict(__name__='_M2_source_'+suffix,__file__=str(path))
    exec(compile(path.read_bytes(),str(path),'exec'),ns)
    return types.SimpleNamespace(**ns)

def reject(call):
    try:call()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Negative accepted')

def provider_controls(provider,ctl,rows):
    class RNG:
        def __init__(self,seed):self.seed=seed
        def initial_seed(self):return self.seed
        def get_state(self):return types.SimpleNamespace(device='cpu',dtype='torch.uint8',numel=lambda:8,numpy=lambda:self.seed.to_bytes(8,'little'))
    class Tensor:
        is_cuda=True;device='cuda:0'
        def __init__(self,values,width=262144):self.values=values;self.shape=(len(values),width)
        def detach(self):return self
        def float(self):return self
        def clone(self):return Tensor(self.values[:],self.shape[1])
        def __getitem__(self,key):
            if isinstance(key,tuple):return self.values[key[0]]
            return Tensor(self.values[key],self.shape[1])
    runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(),requests={},sampler=types.SimpleNamespace())
    meta=types.SimpleNamespace(generators={},no_penalties=True)
    specs=ctl.specs(rows,'/original/adapter');states={r['external_request_id']:dict(r) for r in specs}
    for row,spec in zip(rows,specs):
        internal=spec['external_request_id']+'-01234567';rng=RNG(spec['seed'])
        runner.requests[internal]=types.SimpleNamespace(req_id=internal,prompt_token_ids=row['prompt_ids'],num_tokens=1303,
            sampling_params=types.SimpleNamespace(seed=spec['seed']),generator=rng,
            lora_request=types.SimpleNamespace(lora_int_id=1,lora_name=ctl.MODEL,lora_path='/original/adapter'))
    def set_rows(indices,discard=False):
        ids=[specs[i]['external_request_id']+'-01234567' for i in indices]
        runner.input_batch.req_ids=ids;runner.input_batch.num_reqs=len(ids)
        runner.input_batch.req_id_to_index={name:i for i,name in enumerate(ids)}
        runner.input_batch.num_computed_tokens_cpu=[0 if discard else 1302]*len(ids)
        runner.optimistic_seq_lens_cpu=[1000 if discard else 1303]*len(ids)
        runner.discard_request_mask=types.SimpleNamespace(np=[discard]*len(ids))
        meta.generators={i:runner.requests[name].generator for i,name in enumerate(ids)}
    set_rows([0,1]);bound=provider.row_bindings(runner,meta,states);assert [r[2]['row_index'] for r in bound]==[0,1]
    set_rows([1]);bound=provider.row_bindings(runner,meta,states);assert bound[0][0]['K6_index']==1
    bad=meta.generators[0];meta.generators[0]=RNG(731731);reject(lambda:provider.row_bindings(runner,meta,states));meta.generators[0]=bad
    runner.input_batch.req_id_to_index={};reject(lambda:provider.row_bindings(runner,meta,states));set_rows([0,1],True)
    assert all(r[2]['discard'] and not r[2]['decode'] for r in provider.row_bindings(runner,meta,states))
    calls=[]
    def penalty(logits,metadata,output_token_ids):return logits
    def topk(logits,generators,k,p):return None
    sampler=runner.sampler;sampler.apply_penalties=penalty;sampler.topk_topp_sampler=types.SimpleNamespace(forward=topk);sampler.logprobs_mode='raw_logprobs'
    def native(logits,metadata,*args):
        calls.append(1);sampler.apply_penalties(logits,metadata,[]);sampler.topk_topp_sampler.forward(logits,metadata.generators,None,None)
        count=logits.shape[0]
        return types.SimpleNamespace(sampled_token_ids=Tensor([11]*count,1),logprobs_tensors=types.SimpleNamespace(logprob_token_ids=Tensor([11]*count,1),logprobs=Tensor([-.5]*count,1)))
    sampler.forward=native
    def observation(**kw):return dict(passed=True,sampled_token_id=kw['sampled_id'],raw_model_logprob=kw['raw_logprob'],sampling_logprob=kw['raw_logprob'])
    extension=provider.build_extension(object,observation,lambda tensor:'a'*64);actor=extension()
    actor.model_runner=runner;actor.device='cuda:0';runner.use_async_scheduling=False
    actor.vllm_config=types.SimpleNamespace(use_v2_model_runner=False,speculative_config=None,model_config=types.SimpleNamespace(enforce_eager=True))
    actor.e2b_begin_m2_distribution_witness(specs)
    sampler.forward(Tensor([1,2]),meta)
    set_rows([0,1]);sampler.forward(Tensor([1,2]),meta)
    set_rows([1]);sampler.forward(Tensor([2]),meta)
    witness=actor.e2b_take_m2_distribution_witness([s['external_request_id'] for s in specs])
    assert calls==[1,1,1] and sampler.forward is native and sampler.apply_penalties is penalty and sampler.topk_topp_sampler.forward is topk
    assert [len(r['steps']) for r in witness['requests']]==[1,2] and [len(r['discarded_prefill_steps']) for r in witness['requests']]==[1,1]
    assert witness['actual_simultaneous_committed_decode'] and witness['restored']
    parsed=[];terminals=[]
    for row,req in zip(rows,witness['requests']):
        token_ids=[11]*len(req['steps']);score=[dict(token='token_id:11',logprob=-.5)]*len(token_ids)
        parsed.append(dict(model=ctl.MODEL,id=req['external_request_id'],prompt_token_ids=row['prompt_ids'],choices=[dict(token_ids=token_ids,
            logprobs=dict(content=score),finish_reason='stop',stop_reason=None,message={})],usage=dict(prompt_tokens=1302,completion_tokens=len(token_ids),total_tokens=1302+len(token_ids))))
        terminals.append(dict(kind='e2b_actual_engine_terminal_v1',finished=True,model=ctl.MODEL,request_id=req['external_request_id'],engine_request_id=req['external_request_id'],
            choice_index=0,prompt_token_ids=row['prompt_ids'],token_ids=token_ids,finish_reason='stop',stop_reason=None))
    assert ctl.verify(witness,rows,parsed,terminals,os.getpid())['native_M2_progress_screen_passed']
    negatives=[]
    mutations=[('seed',lambda w:w['requests'][1]['steps'][0].update(actual_sampling_seed=731731)),
        ('action',lambda w:w['requests'][1]['steps'][0].update(action_index=7)),
        ('q',lambda w:w['requests'][0]['steps'][0].update(sampling_logprob=float('nan'))),
        ('discard',lambda w:w['requests'][0]['steps'][0]['commit_observation'].update(discard=True)),
        ('extra_row',lambda w:w['calls'].append(dict(index=3,rows=[dict(request_id='foreign')],native_sampler_called_once=True))),
        ('M2_claim',lambda w:w.update(actual_simultaneous_committed_decode=False)),
        ('restoration',lambda w:w.update(restored=False)),
        ('provider_pin',lambda w:w.update(provider_sha256='0'*64))]
    for name,change in mutations:
        changed=copy.deepcopy(witness);change(changed);reject(lambda:ctl.verify(changed,rows,parsed,terminals,os.getpid()));negatives.append(name)
    sampler.forward=lambda *a:(_ for _ in ()).throw(RuntimeError('Injected native failure'))
    failing=sampler.forward;actor.e2b_begin_m2_distribution_witness(specs);set_rows([0,1])
    try:sampler.forward(Tensor([1,2]),meta)
    except RuntimeError:pass
    else:raise AssertionError('Failure missing')
    assert actor._e2b_m2_arm['raw'] is actor._e2b_m2_arm['topk'] is actor._e2b_m2_arm['penalty'] is None
    actor.e2b_take_m2_distribution_witness([s['external_request_id'] for s in specs]);assert sampler.forward is failing
    return negatives

def construction_controls(assembly,worker,prep):
    ns=assembly.original_namespace();enc=ns['encoded'];ref=ns['ref']
    def retained(item):return json.loads(Path(item['path']).read_bytes())
    identity=retained(ns['IDENTITY']);interpreter=retained(ns['INTERPRETER_IDENTITY']);original=retained(prep['retained_original_packet'])
    prep_ref=ref(str(H/(P+'preparation-v1.json')),prep)
    review=dict(source_review_passed=True,blockers=[],preparation=prep_ref,reviewed_source_sha256=prep['source_sha256'])
    review_ref=ref(str(H/(P+'RAM-independent-review.json')),review);boot=identity['boot_id'];stamp=10**15
    dispatch=dict(schema='e2b_private_expand_fresh_root_dispatch_v1',root_authorized_once=True,boot_id=boot,observed_monotonic_ns=stamp,
        GPU0_UUID=ns['UUID'],identity_receipt=ns['IDENTITY'],header_authority=ns['IDENTITY'],model_stat=identity['model']['stat'],adapter_stat=identity['adapter']['stat'],
        queue_snapshot=dict(availability={str(i):['free',False] for i in range(6)},running=[],pending=[],orphaned_jobs=[],paused=False,sensing_error=None),
        owner_snapshot=dict(gpus=[dict(index=0,uuid=ns['UUID'],owners=[])]),allowed_external_owners=[],process_identities={},compute_snapshot=dict(rows=[]),
        interpreter=dict(path=ns['INTERPRETER'],realpath=interpreter['realpath'],stat=interpreter['stat'],identity_receipt=ns['INTERPRETER_IDENTITY']),
        port=dict(host='127.0.0.1',port=18080,available=True),disk_headroom_bytes=4*2**30,no_service_started=True,
        lease_admission=dict(GPU0_UUID=ns['UUID'],queue_acquires_original_leases=True,worker_inherited_lease_FD_guard_retained=True,
            queue_provider=dict(path=str(ns['ROOT']/'benchmarks/training_perf/gpu_queue.py'),sha256=prep['source_sha256'][str(ns['ROOT']/'benchmarks/training_perf/gpu_queue.py')]),
            actor_provider=dict(path=str(H/'e2b_actor_density_v1.py'),sha256=prep['source_sha256'][str(H/'e2b_actor_density_v1.py')])))
    context=dict(boot_id=boot,monotonic_ns=stamp+1,model_stat=identity['model']['stat'],adapter_stat=identity['adapter']['stat'],
        interpreter_realpath=interpreter['realpath'],interpreter_stat=interpreter['stat'],source_sha256=prep['source_sha256'])
    refs={k:dict(path=str(H/(P+'RAM-'+k+'.json')),bytes=1,sha256='a'*64) for k in ('dispatch','decision','cost')}
    products=assembly.construct(prep,review,identity,original,dispatch,interpreter,context,refs,prep_ref,review_ref)
    assert len(products['plan']['source_sha256'])==len(prep['source_sha256'])+1 and products['plan']['arms']==['native_M2']
    tokens={('SOURCE:'+k+':'+v).encode():v for k,v in prep['source_sha256'].items()}
    ram={k:('SOURCE:'+k+':'+v).encode() for k,v in prep['source_sha256'].items()}
    ram[prep_ref['path']]=enc(prep);ram[prep['retained_original_packet']['path']]=Path(prep['retained_original_packet']['path']).read_bytes()
    for key in ('packet','authority'):ram[assembly.OUTPUTS[key]]=enc(products[key])
    class Hashes:
        @staticmethod
        def sha256(raw=b''):return types.SimpleNamespace(hexdigest=lambda:tokens[raw]) if raw in tokens else hashlib.sha256(raw)
    class RAMPath(str):
        def resolve(self):return self
        def is_absolute(self):return self.startswith('/')
        def is_symlink(self):return False
        def read_bytes(self):return ram[str(self)]
        def read_text(self):assert str(self)=='/proc/sys/kernel/random/boot_id';return boot
        def stat(self):return types.SimpleNamespace(st_size=len(self.read_bytes()))
    owner=worker.authority_provider();gate=types.FunctionType(owner.current_gate.__code__,{**owner.current_gate.__globals__,
        'Path':RAMPath,'hashlib':Hashes,'os':types.SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES':ns['UUID']}),'PREPARATION':RAMPath(prep_ref['path'])})
    # Clone helper methods with the exact same RAM backend; never replace a guard with a resolver stub.
    gate.__globals__.update({name:types.FunctionType(getattr(owner,name).__code__,gate.__globals__) for name in ('metadata','packet_rebind','external_owner_contract')})
    assert gate(products['plan'],prep,prep_ref)==boot
    altered=copy.deepcopy(products['plan']);altered['source_sha256']['/extra']='f'*64;reject(lambda:gate(altered,prep,prep_ref))
    missing=copy.deepcopy(review);missing['reviewed_source_sha256'].pop(str(H/'e2b_actor_density_v1.py'))
    reject(lambda:assembly.construct(prep,missing,identity,original,dispatch,interpreter,context,refs,prep_ref,review_ref))
    stale=copy.deepcopy(dispatch);stale['observed_monotonic_ns']-=61*10**9
    reject(lambda:assembly.construct(prep,review,identity,original,stale,interpreter,context,refs,prep_ref,review_ref))
    queue=ns['ROOT']/'benchmarks/training_perf/gpu_queue.py';source=queue.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    qns=dict(Path=Path,sys=sys,math=math,ROOT=ns['ROOT'],SCRIPTS=ns['ROOT']/'benchmarks/training_perf',sha=lambda name:products['manifest']['source_sha256'][str(name)])
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(queue)+':actual-validate','exec'),qns)
    assert qns['validate'](products['manifest'])==products['manifest']
    # Actual new main/run and actual private original run reach its first model gate.
    # The sentinel explicitly holds header/lease/service execution; it is not a runtime proof.
    plan_ref=ref(assembly.OUTPUTS['plan'],products['plan']);ram[plan_ref['path']]=enc(products['plan'])
    class PreModel(Exception):pass
    reached=[]
    def private_execution(code,namespace):
        exec(code,namespace)
        assert code.co_filename.endswith(':native-M2-observer-cohort')
        def before_model(plan):
            assert plan['schema']=='e2b_original_K6_native_M2_plan_v1' and plan['arms']==['native_M2']
            reached.append('original_preflight');raise PreModel()
        namespace['preflight']=before_model
    runtime_owner=types.SimpleNamespace(**vars(owner));runtime_owner.current_gate=gate
    runtime_owner.metadata=gate.__globals__['metadata']
    wns={**vars(worker),'Path':RAMPath,'PREPARATION':RAMPath(prep_ref['path']),
        'authority_provider':lambda:runtime_owner,'exec':private_execution,
        'os':types.SimpleNamespace(sched_getaffinity=lambda pid:{43,44,45},sched_setaffinity=lambda pid,cpus:None)}
    wns['run']=types.FunctionType(worker.run.__code__,wns)
    old=sys.argv;sys.argv=['worker','--run','--plan',plan_ref['path'],'--plan-sha',plan_ref['sha256'],'--output',str(H/(P+'RAM-output'))]
    try:
        try:types.FunctionType(worker.main.__code__,wns)()
        except PreModel:pass
        else:raise AssertionError('Original pre-model boundary missing')
    finally:sys.argv=old
    assert reached==['original_preflight']
    return ['exact_map_extra','published_missing_lease_provider','fresh_authority_age'],len(prep['source_sha256'])

def check():
    started=time.monotonic();reads=dict(bytes=0,opens=0,max_file_bytes=0)
    def audit(event,args):
        if event != 'open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0]));mode=args[1]
        if mode is not None and any(token in mode for token in ('w','a','+','x')):
            assert path == H/(P+'proof-v1.json');return
        if not path.is_absolute():path=Path.cwd()/path
        if path.is_relative_to(H.parents[2]):
            assert path.suffix in ('.py','.json','.md') and (not path.is_relative_to(H.parents[2]/'models') or path.name=='config.json')
            size=path.stat().st_size;assert size <= (2**21 if path.suffix=='.json' else 2**24)
            reads['bytes']+=size;reads['opens']+=1;reads['max_file_bytes']=max(reads['max_file_bytes'],size)
            assert reads['bytes'] <= 32*2**20
    sys.addaudithook(audit)
    provider=load('provider-v1.py');ctl=load('controller-v1.py');worker=load('worker-v1.py');assembly=load('assemble-v1.py');prepare=load('prepare-v1.py')
    rows=ctl.operands();assert all(json.dumps(json.loads(r['request_utf8']),separators=(',',':'))==r['request_utf8'] for r in rows)
    indexed,original,seams=provider.indexed_observer_source();assert len(seams)==9;compile(indexed,'indexed','exec')
    lifecycle,changes=worker.fork_source();assert len(changes)==20;compile(lifecycle,'owned-native-M2','exec')
    negatives=provider_controls(provider,ctl,rows)
    prep=prepare.build();more,count=construction_controls(assembly,worker,prep);negatives+=more
    argv=worker.actor_command(json.loads(Path(prep['retained_original_packet']['path']).read_bytes()))
    assert '--enforce-eager' in argv and '--compilation-config' not in argv and argv[argv.index('--max-num-seqs')+1]=='6'
    old=sys.argv
    try:
        sys.argv=['source-only']
        for suffix in ('worker-v1.py','assemble-v1.py','controller-v1.py','provider-v1.py','runtime-v1.py'):
            path=H/(P+suffix);exec(compile(path.read_bytes(),str(path),'exec'),dict(__name__='__main__',__file__=str(path),print=lambda *a,**k:None))
    finally:sys.argv=old
    assert 'torch' not in sys.modules and 'vllm' not in sys.modules
    return dict(schema='e2b_original_K6_native_M2_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
        gates=['Original exact two rendered bodies/seeds/prompt/task joins','Nine-row-seam whole original observer inverse; mathematical bodies unchanged',
            'Actual row mapping follows native generator through row1→row0 and chunked-prefill discard',
            'Actual indexed wrapper calls one native sampler per batch; all rows accounted; native failure restores callbacks',
            'Actual original parse_chat and new indexed q/RNG/commit/terminal ledger controls',
            'Twenty-seam whole original native actor lifecycle inverse and exact eager native argv',
            'Pure original root constructor→complete actual current_gate→actual queue.validate, same published source map',
            'Actual worker.main/run→actual current_gate→private original run→pre-model sentinel; header/lease/service held',
            'Physical defaultoff all five entries; no framework/network/actor actions'],negative_controls=negatives,
        source_count=count,source_metadata_read_accounting=reads,source_digest_fixture='Strict declared RAM source tokens; immutable metadata/generated products real SHA; no fresh software hash authority',
        runtime_numerics=False,actual_GPU_HTTP_service_lease_actions=0,actual_model_header_DSO_tensor_trace_archive_bytes=0,
        runtime_fit_M2_quality_performance_held=True,wall_seconds=time.monotonic()-started,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    result=check();path=H/(P+'proof-v1.json')
    with path.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=result['passed'],gates=len(result['gates']),negative_controls=len(result['negative_controls']),source_count=result['source_count'])))
