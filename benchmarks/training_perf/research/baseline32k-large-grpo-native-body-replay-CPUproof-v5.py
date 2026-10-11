"""Native API metric/source inverse and host-only receipt paths; no GPU/model execution."""
import ast
import copy
import os
from pathlib import Path
import resource
import tempfile
import time
from types import SimpleNamespace as S
runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
controller = __import__('baseline32k-large-grpo-native-body-replay-controller-v5')
root = __import__('baseline32k-large-grpo-native-body-replay-root-v5')
require = runtime.require

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {45},'CPU45 only')
    start = time.monotonic();fixture = root.fixture();runtime.write(runtime.FIXTURE,fixture)
    require(runtime.original_run.__code__ is runtime.prior.run_native.__code__
        and runtime.terminal is runtime.prior.terminal and runtime.engine_options() == runtime.prior.engine_options(),
        'Warm protocol/terminal/native model options unchanged')
    for name in ('install','uninstall','check_fixture'):
        require(getattr(runtime,name).__code__ is getattr(runtime.prior,name).__code__
            and getattr(runtime,name).__globals__ is vars(runtime),'Native body observer arithmetic unchanged')
    for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
        require(getattr(controller,name).__code__ is getattr(controller.prior,name).__code__
            and getattr(controller,name).__globals__ is vars(controller),'Actual controller route and guards unchanged')
    require(controller.runtime is runtime and root.runtime is runtime and root.controller is controller,
        'Exact runtime/controller/preparer version5 bindings')
    require(root.admit.__code__.co_code == root.prior.admit.__code__.co_code
        and sum(a != b for a,b in zip(root.admit.__code__.co_consts,root.prior.admit.__code__.co_consts)) == 3,
        'Root admission changes only three version path constants')
    site = runtime.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    cls = next(n for n in ast.parse((site/'outputs.py').read_bytes()).body
        if isinstance(n,ast.ClassDef) and n.name == 'RequestOutput')
    constructor = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == '__init__')
    require('num_cached_tokens' in {x.arg for x in constructor.args.args},'Actual native RequestOutput metric field')
    require(any(isinstance(n,ast.Assign) and any(isinstance(x,ast.Attribute) and x.attr == 'num_cached_tokens'
        for x in n.targets) and isinstance(n.value,ast.Name) and n.value.id == 'num_cached_tokens'
        for n in ast.walk(constructor)),'Native API metric copied without transformation')
    processor = (site/'v1/engine/output_processor.py').read_text()
    require('engine_core_output.prefill_stats.num_cached_tokens' in processor,
        'Actual API metric originates in native EngineCore prefill stats')
    paths = []
    for hits,score in ((1232,-.20557081699371338),(0,-.22893142700195312),(None,None)):
        events = []
        with tempfile.TemporaryDirectory(prefix='body-cache-metric-CPUproof-') as temp:
            out = Path(temp)
            class Engine:
                def __init__(self,**kwargs):
                    require(kwargs == runtime.engine_options(),'Unchanged native engine options');events.append('constructor')
                    self.llm_engine = S(engine_core=S(shutdown=lambda timeout:events.append('shutdown')))
                def reset_prefix_cache(self):events.append('reset');return True
                def collective_rpc(self,function,timeout,args=()):
                    if function is runtime.install:
                        require(args[0]['fixture'] == fixture,'Exact new callback fixture');events.append('install')
                        return [dict(installed=True)]
                    require(function is runtime.uninstall,'Only observer restoration');events.append('uninstall')
                    return [dict(restored_original_sample=True,observations=1)]
                def generate(self,prompts,params,use_tqdm):
                    require(not use_tqdm and params == dict(temperature=1,top_p=1,top_k=0,max_tokens=1,logprobs=0),
                        'Unchanged sampling kwargs')
                    length = len(prompts[0]['prompt_token_ids'])
                    require(prompts[0]['prompt_token_ids'] == fixture['prompt_token_ids'][:length],
                        'Exact represented warm/target input')
                    if length == 1240:events.append('warm');cached = 0
                    else:
                        require(length == 1610,'Actual target geometry');events.append('target');cached = hits
                        if score is not None:runtime.write(out/'native-body-witness.json',dict(native_q=score,
                            postsoftcap_sampler_logits_sha256=fixture['historical_native_postsoftcap_sampler_logits_sha256'],
                            final_chunk_computed_tokens=1232 if hits else 1024,final_chunk_scheduled_tokens=378 if hits else 586))
                    return [S(outputs=[S(token_ids=[7])],num_cached_tokens=cached)]
            try:
                value = runtime.run_native(out,fixture,Engine,lambda **kwargs:kwargs)
                require(hits is not None and value['historical_q_reproduced'] == (hits == 1232)
                    and value['optimizer_steps'] == value['new_rollouts'] == value['complete_cycles'] == 0,
                    'Original terminal gates/scope preserved')
            except ValueError:
                require(hits is None,'Only missing actual cache metric rejected')
            require(runtime.read(out/'warm-prefix-cache.json')['actual_num_cached_tokens'] == 0
                and runtime.read(out/'target-prefix-cache.json')['actual_num_cached_tokens'] == hits,
                'Actual API metric retained before rejection, never inferred from final offset')
            require(events == ['constructor','reset','warm','install','target','uninstall','shutdown'],
                'Complete actual protocol lifecycle and cleanup after both decisions/missing metric')
            paths.append(events)
    import torch
    require(not torch.cuda.is_initialized(),'CPU-only native codec source proof')
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    old = os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION');os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    try:
        wire=(0,1,'collective_rpc',(runtime.install,30,({'fixture':fixture,'output':'/not-executed'},),None))
        decoded=MsgpackDecoder().decode(MsgpackEncoder().encode(wire))
        require(decoded[3][0] is runtime.install and decoded[3][2][0]['fixture'] == fixture,
            'Actual native codec binds new source module/fixture exactly')
    finally:
        if old is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']=old
    require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 2*2**30,
        'No GPU work or model allocation; actualRSS≤2GiB')
    proof=dict(passed=True,checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,CPU_affinity=[45],
        GPU_framework_calls=0,CUDA_initialized=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        native_API_cache_metric_source_proven=True,unchanged_native_math_observer_and_controller=True,
        actual_Msgpack_private_module_identity=True,actual_host_metric_terminal_paths=paths,
        missing_cache_metric_rejected_after_receipt=True,protocol_facades_are_not_cache_or_q_measurements=True,
        numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(path):runtime.sha(path) for path in (Path(__file__).resolve(),Path(runtime.__file__).resolve(),
            controller.ENTRY,Path(root.__file__).resolve(),site/'outputs.py',site/'v1/engine/output_processor.py')})
    runtime.write(root.PROOF,proof)
    print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__ == '__main__':main()
