"""Exact retained capacity registration and real installer callback fixtures."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import FunctionType, ModuleType, SimpleNamespace
import grpo31_TRAIN7_action_journal_requests_resume_20261009_v5 as writer
import grpo31_TRAIN7_action_journal_install_resume_20261009_v5 as installer

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
require = writer.require


def request(native, body):
    return SimpleNamespace(req_id=native, prompt_token_ids=body['prompt'],
        sampling_params=SimpleNamespace(**{k: v for k, v in body.items() if k not in ('prompt', 'model')}))


def binding():
    return dict(pid=os.getpid(), invocation_id='SOURCE-ONLY-V5', activation_nonce='SOURCE-ONLY-NONCE',
        policy_version='base', source_vector_sha256='1'*64, writer_source_sha256=writer.streamed_sha(writer.__file__))


def journal(folder):
    folder.mkdir(mode=0o700); (folder/'capture').mkdir(mode=0o700)
    return writer.RequestJournals(folder, lambda *args: None, binding(), 403570688, 32*2**30)


def emit(write, native, meta, position=0, bad_token=False, bad_schema=False):
    raw=dict(pid=os.getpid(), invocation_id='SOURCE-ONLY-V5', native_request_id=native, position=position,
        prompt_token_count=meta['registered_prompt_token_count'], prompt_sha256=meta['registered_prompt_sha256'],
        policy_version='base', selected_token_id=17+position, current_native_logprob=-.5)
    if bad_schema: raw['unreviewed_payload']='x'*4097
    name=write('current-head-raw', native, position, raw)
    write('worker', native, position, dict(raw, sampled_token_id=99 if bad_token else 17+position))
    committed=dict(raw, raw_current_receipt=name,
        raw_current_receipt_sha256=hashlib.sha256(writer.codec.canonical(raw)).hexdigest())
    return write('current-head-worker', native, position, committed)


def actual_capacity_body(service, retained):
    # The real original current request function is stopped at its first write,
    # before urllib/HTTP/owner observation or any service operation.
    class Captured(BaseException): pass
    bodies=[]
    def capture(path, body):
        require(path.name=='request.json', 'First unchanged original capacity body write')
        bodies.append(body); raise Captured()
    original=service.prior.request
    d=SimpleNamespace(preflight=lambda path: {'diagnostic_role':'actor'}, require=require,
        ADAPTERS=ROOT/'grpo_workstation_lab/adapters', write=capture)
    fn=FunctionType(original.__code__, dict(original.__globals__, d=d, owned=lambda path: {'source_only':True}),
        original.__name__, original.__defaults__, original.__closure__)
    old_path=list(sys.path)
    scratch=H/'grpo31-TRAIN7-journal-capacity-source-fixtures-v5'
    scratch.mkdir(mode=0o700)
    try:
        try: fn(scratch/'manifest.json', scratch/'actual-original-body', capacity=True)
        except Captured: pass
    finally: sys.path[:]=old_path
    require(bodies==[retained], 'Actual original current capacity constructor equals complete retained raw body')
    return scratch, {'actual_original_request_bytecode_unchanged':True,
        'complete_retained_body_equal':True, 'stopped_before_HTTP_and_service_observation':True,
        'numeric_constructor':'single5090_capacity_numeric_v2.request_body',
        'input_tokens':len(retained['prompt']), 'output_tokens':retained['max_tokens']}


def run(service, runtime, body):
    scratch, constructor=actual_capacity_body(service, body)
    require(body['prompt']==[2]+[235]*32759 and body['max_tokens']==8 and body['ignore_eos'] is True,
        'Actual retained original full-prefill capacity')
    base=journal(scratch/'API'); base.register_request(request('capacity-source-only',body))
    require(base.requests['capacity-source-only']['requested_max_output_tokens']==8, 'Current capacity8 enforced')
    emit(base.write,'capacity-source-only',base.requests['capacity-source-only']);base.finish('capacity-source-only')
    episode=dict(body,prompt=[2,3,4],max_tokens=2048,ignore_eos=False,seed=2026092902)
    for native in ('episode-A','episode-B'):
        base.register_request(request(native,episode)); emit(base.write,native,base.requests[native])
    other=base.contexts['episode-B']['fd'];base.finish('episode-A');os.fstat(other);base.finish('episode-B')
    base.require_committed_worker_return()
    negatives=[]
    for name, bad in [('old_balanced',dict(body,prompt=[2]+[235]*16383,max_tokens=16384)),
        ('wrong_prompt',dict(body,prompt=[2]+[235]*32758)),('wrong_capacity_output',dict(body,max_tokens=9)),
        ('wrong_capacity_seed',dict(body,seed=43)),('multiple_choices',dict(body,n=2)),
        ('over_episode_limit',dict(episode,max_tokens=2049)),('episode_ignore_eos',dict(episode,ignore_eos=True))]:
        obj=journal(scratch/name)
        try: obj.register_request(request('negative-'+name,bad))
        except ValueError as exc: negatives.append({'case':name,'error':str(exc)})
        else: raise ValueError('Negative capacity/episode accepted: '+name)
    for name, req in [('second_capacity',request('second-capacity',body)),('native_reuse',request('episode-A',episode))]:
        try: base.register_request(req)
        except ValueError as exc: negatives.append({'case':name,'error':str(exc)})
        else: raise ValueError('Reuse accepted: '+name)
    for name in ('token','schema','fsync'):
        obj=journal(scratch/name);native='negative-'+name;obj.register_request(request(native,episode))
        saved=os.fsync
        def fail(fd):
            if native in obj.contexts and fd==obj.contexts[native]['fd']:
                raise OSError('Retained source-only fsync failure')
            return saved(fd)
        if name=='fsync': os.fsync=fail
        try:
            try: emit(obj.write,native,obj.requests[native],bad_token=name=='token',bad_schema=name=='schema')
            except (ValueError,OSError) as exc: negatives.append({'case':name,'error':str(exc)})
            else: raise ValueError('Token/schema/fsync negative accepted')
        finally: os.fsync=saved
        ctx=obj.contexts[native]
        require(ctx['acked']==0 and not (ctx['folder']/'completed.json').exists(), 'Failed action earns no ack')
        if name=='fsync':
            frames,tail=writer.codec.recover(ctx['path'].read_bytes(),ctx['binding'])
            require(len(frames)==1 and tail is None and len(ctx['pending'])==3,
                'Valid bytes with failed fsync remain zero executed acknowledgement')
        rejected_returns=([obj.require_committed_worker_return] if ctx['pending'] else [])+[lambda:obj.finish(native)]
        for fn in rejected_returns:
            try: fn()
            except ValueError: pass
            else: raise ValueError('Failed action earned synchronous return/completion')
        os.close(ctx['fd'])
    rows=[]
    for folder in sorted((base.artifact/'action-journals').iterdir()):
        installed=json.loads((folder/'install.json').read_text());done=json.loads((folder/'completed.json').read_text())
        frames,tail=writer.codec.recover((folder/'actions.journal').read_bytes(),installed['binding'])
        require(tail is None and len(frames)==done['successful_action_fsync_ack_count']==1,
            'One complete frame plus one independently executed fsync acknowledgement')
        for record in frames[0]['records']:
            require((base.capture/record['name']).read_bytes()==record['payload'],'Exact unchanged staged record bytes')
        rows.append({'role':installed['binding']['original_request_role'],
            'prompt_tokens':installed['binding']['prompt_token_count'],
            'output_cap':installed['binding']['requested_max_output_tokens'],'actions':1})

    # Execute the real installer and its installed register/write/postprocess/finish
    # callbacks. Framework endpoints below are explicitly inert source fixtures.
    artifact=scratch/'installer';artifact.mkdir(mode=0o700);(artifact/'capture').mkdir(mode=0o700)
    (artifact/'resident').mkdir(mode=0o700)
    authority=artifact/'train7-action-journal-runtime-admission-v5.json'
    payload=dict(runtime,root_authorized_once=True,default_off=False,
        source_sha256={str(Path(writer.__file__)):writer.streamed_sha(writer.__file__),
            str(Path(installer.__file__)):writer.streamed_sha(installer.__file__)})
    authority.write_text(json.dumps(payload))
    calls=[]
    head=ModuleType('native_current_head_capture_v1')
    head.install=lambda:calls.append('original_head_install')
    head.source=SimpleNamespace(ROOT=ROOT);head._artifact=artifact;head.BASE_SHA='2'*64;head.BASIS='SOURCE-ONLY'
    head._manifest={'policy_version':'base','train7_action_journal_admission':{'path':str(authority),'sha256':writer.streamed_sha(authority)},
        'source_sha256':{str(Path(installer.__file__).relative_to(ROOT)):writer.streamed_sha(installer.__file__)}}
    (artifact/'manifest.json').write_text(json.dumps(head._manifest))
    (artifact/'resident'/('resident-pp0-'+str(os.getpid())+'.json')).write_text(json.dumps(
        {'pid':os.getpid(),'pp_rank':0,'boot_id':'SOURCE-ONLY-NONCE','invocation_id':'SOURCE-ONLY-V5'}))
    ordinary=SimpleNamespace(_write=lambda *args:calls.append('original_side_write'),
        register=lambda runner,req:calls.append('original_register') or 'original-register-result',
        classify_request=lambda req:False,capture_postprocess=lambda *args,**kwargs:'original-postprocess-result')
    head.ordinary=ordinary
    activation=ModuleType('vllm30_v2_activation_v5');activation.BOOT_ID='SOURCE-ONLY-NONCE'
    resident=ModuleType('vllm30_v2_resident_hook_v5')
    resident.after_request_finished=lambda runner,native:calls.append('original_finish') or 'original-finish-result'
    names={'native_current_head_capture_v1':head,'vllm30_v2_activation_v5':activation,'vllm30_v2_resident_hook_v5':resident}
    previous={name:sys.modules.get(name) for name in names};env={name:os.environ.get(name) for name in ('GRPO_LAB_TRAIN7_ACTION_JOURNAL_ADMISSION','INVOCATION_ID')}
    try:
        sys.modules.update(names);os.environ['GRPO_LAB_TRAIN7_ACTION_JOURNAL_ADMISSION']=str(authority);os.environ['INVOCATION_ID']='SOURCE-ONLY-V5'
        installer.install()
        native='actual-retained-body-source-only-callback'
        require(ordinary.register(None,request(native,body))=='original-register-result','Real register callback preserves original return')
        meta={'registered_prompt_token_count':len(body['prompt']),
            'registered_prompt_sha256':hashlib.sha256(json.dumps(body['prompt'],separators=(',',':')).encode()).hexdigest()}
        emit(ordinary._write,native,meta)
        require(ordinary.capture_postprocess()=='original-postprocess-result','Real committed callback preserves original return')
        require(resident.after_request_finished(None,native)=='original-finish-result','Real native finish callback preserves original return')
        done=list((artifact/'action-journals').glob('*/completed.json'))
        require(len(done)==1 and json.loads(done[0].read_text())['successful_action_fsync_ack_count']==1,
            'Real original installer callbacks earn one source-fixture executed ack')
    finally:
        for name, prior in previous.items():
            if prior is None:sys.modules.pop(name,None)
            else:sys.modules[name]=prior
        for name, prior in env.items():
            if prior is None:os.environ.pop(name,None)
            else:os.environ[name]=prior
    return {'actual_current_capacity_constructor':constructor,'requests':rows,'negatives':negatives,
        'real_installer_callback_execution':{'register_write_postprocess_finish':True,'original_returns_preserved':True,
            'executed_source_fixture_fsync_acks':1,'calls':calls,'framework_endpoints_explicitly_inert':True},
        'original_frame_codec_and_materialized_triplet_bytes_unchanged':True,
        'failed_fsync_retains_valid_frame_but_no_ack':True,'retained_source_fixture_directory':str(scratch),
        'GPU_HTTP_services_model_or_queue_calls':0,'actual_capacity_or_episode_qualification':False}
