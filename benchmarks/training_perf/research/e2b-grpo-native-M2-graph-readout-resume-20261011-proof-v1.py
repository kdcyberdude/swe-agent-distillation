"""Focused graph-witness/lifecycle composition controls; no actor artifacts."""
import ast,contextlib,copy,hashlib,io,json,os,resource,sys,time
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-readout-resume-20261011-'
def ref(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def rejects(call):
    try:call()
    except ValueError:return
    raise AssertionError('Invalid witness admitted')
def main():
    start=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2)
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    path=H/(P+'reader-v1.py');raw=path.read_bytes();reader=ModuleType('_graph_reader_proof');reader.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(reader))
    passive=reader.load(reader.PASSIVE,reader.PASSIVE_SHA)
    provider=reader.load(H/(reader.GRAPH+'provider-v1.py'),reader.PROVIDER_SHA)
    worker=reader.load(H/(reader.GRAPH+'worker-v1.py'),reader.PINS[reader.GRAPH+'worker-v1.py'])
    # The real lifecycle is rendered for each arm; stop before its first job read.
    captured=[]
    class SourceStop(Exception):pass
    native_transform=reader.graph_code
    def stop(code):
        changed=native_transform(code);captured.append(changed);ast.parse(changed);raise SourceStop
    reader.graph_code=stop
    try:
        for mode in ('serial','concurrent'):
            try:reader.lifecycle(mode)
            except SourceStop:pass
            else:raise AssertionError('Composition must stop before actual reads')
    finally:reader.graph_code=native_transform
    assert len(captured)==2
    for code in captured:
        assert "prep['source_count'] == 173" in code and "head['enforce_eager'] is False" in code
        assert '_graph_head(head)' in code and '_review_gate(reads,admitted,prep)' in code and '_release_gate(queue,LABEL)' in code
        assert "H/(Q+'preparation-v1.json')" in code and "H/(Q+'worker-v1.py')" in code
    fields=dict(realized_head_dtype='torch.float32',realized_soft_cap=30.,realized_scale=1.,realized_logits_as_input=False,
        top_hf_head_dtype='float32',text_hf_head_dtype='float32',language_hf_head_dtype='float32',head_weight_dtype='torch.bfloat16',
        head_weight_shape=[262144,1536],classic_runner=True,enforce_eager=False,async_scheduling=False,max_model_len=32768,
        decode_graph=dict(arm='graph',compilation_mode=0,cudagraph_mode='FULL_DECODE_ONLY',capture_sizes=[1,2],max_capture_size=2,
            specialize_lora=True,warmups=1,max_loras=1,specialize_active_lora=False,breakable='0',estimate_applied='1',
            startup_observer_restored=True,startup_observations=[dict(method='profile_cudagraph_memory',original_called_once=True,returned_bytes=1),
                dict(method='capture_model',original_called_once=True,returned_bytes=1)]))
    original_sha=provider.sha(provider.STARTUP)
    fields['decode_graph'].update(startup_original_source_sha256=original_sha,
        startup_generated_source_sha256=hashlib.sha256(provider.startup_source(original_sha).encode()).hexdigest(),
        passive_provider_original_source_sha256=provider.PASSIVE_SHA,
        passive_provider_generated_source_sha256=hashlib.sha256(provider.passive_source().encode()).hexdigest(),graph_provider_sha256=reader.PROVIDER_SHA)
    assert worker.check_head(fields) is fields
    for key,value in [('capture_sizes',[1]),('startup_observer_restored',False),('graph_provider_sha256','f'*64)]:
        bad=copy.deepcopy(fields);bad['decode_graph'][key]=value;rejects(lambda:worker.check_head(bad))
    bad=copy.deepcopy(fields);bad['enforce_eager']=True;rejects(lambda:worker.check_head(bad))
    def fixture(n):
        ids=['r'+str(i) for i in range(n)]
        descriptor=dict(num_tokens=n,num_reqs=n,uniform=True,has_lora=True,num_active_loras=n)
        model=dict(model_call_index=0,request_ids=ids,num_reqs=n,computed_tokens=[1302]*n,prompt_tokens=[1302]*n,runtime_mode='FULL',descriptor=descriptor)
        wrapper=dict(model_call_index=0,runtime_mode='FULL',wrapper_mode='FULL',descriptor=descriptor,entry_graph_existed=True,actual_replay_calls=1)
        return dict(requests=[{'internal_request_id':r} for r in ['r0','r1']],native_graph_observation=dict(forwards=[model],wrappers=[wrapper],
            actual_replay_calls=1,actual_two_row_graph_replay=n==2,model_forward_restored=True,wrapper_call_restored=True,replay_restored=True))
    assert provider.graph_gate(fixture(1)) is False and provider.graph_gate(fixture(2)) is True
    mutations=[lambda g:g.update(actual_replay_calls=0),lambda g:g.update(replay_restored=False),lambda g:g.update(actual_two_row_graph_replay=False),
        lambda g:g['wrappers'][0].update(entry_graph_existed=False),lambda g:g['wrappers'][0].update(actual_replay_calls=0),
        lambda g:g['forwards'][0].update(request_ids=['foreign','r1']),lambda g:g['forwards'][0].update(computed_tokens=[1200,1302])]
    for mutate in mutations:
        bad=fixture(2);mutate(bad['native_graph_observation']);rejects(lambda:provider.graph_gate(bad))
    queue=dict(sensing_error=None,running=['other_root_job'],pending=[],orphaned_jobs=[])
    assert reader.release_gate(queue,'closed_graph_job')
    for key in ('running','pending','orphaned_jobs'):
        bad=copy.deepcopy(queue);bad[key]=['closed_graph_job'];rejects(lambda:reader.release_gate(bad,'closed_graph_job'))
    rejects(lambda:reader.release_gate(dict(queue,sensing_error='unknown'),'closed_graph_job'))
    # Use actual retained Reads and exact frozen source-review/assembly metadata.
    old=reader.load(passive.OLD,passive.OLD_SHA);reads=old.Reads()
    prep_path=H/(reader.GRAPH+'preparation-v1.json');prep=reads.read(prep_path,reader.PREP_SHA)
    admitted=dict(source_preparation=reads.refs[str(prep_path)])
    reader.review_gate(reads,admitted,prep)
    broken=copy.deepcopy(prep);broken['source_sha256'].pop(next(iter(broken['source_sha256'])))
    rejects(lambda:reader.review_gate(reads,admitted,broken))
    saved=sys.argv;output=io.StringIO()
    try:
        sys.argv=[str(path)]
        with contextlib.redirect_stdout(output):exec(compile(raw,str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
    finally:sys.argv=saved
    assert json.loads(output.getvalue())==dict(default_off=True,actual_reads=0)
    assert not any(name in sys.modules for name in ('torch','vllm','numpy'))
    result=dict(schema='e2b_native_graph2_readout_source_proof_v1',passed=True,gates=7,negative_controls=16,
        reader=ref(path),passive_reader=ref(reader.PASSIVE),graph_worker=ref(H/(reader.GRAPH+'worker-v1.py')),
        graph_provider=ref(H/(reader.GRAPH+'provider-v1.py')),preparation=ref(prep_path),
        exact_original_request_interval_cleanup_and_diagnostic_prerequisite_reused=True,
        actual_rendered_lifecycle_stopped_before_job_reads=True,graph_head_provenance_and_cached_replay_controls=True,
        serial_one_row_allowed_concurrent_two_row_required=True,release_scope_exact_job_not_all_GPU_free=True,
        actual_job_tensor_model_framework_GPU_queue_service_lease_actions=0,
        numerical_performance_quality_fit_fullcycle_held=True,
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-start,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_review_metadata_bytes=reads.bytes))
    out=H/(P+'proof-v1.json');assert not out.exists();out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
