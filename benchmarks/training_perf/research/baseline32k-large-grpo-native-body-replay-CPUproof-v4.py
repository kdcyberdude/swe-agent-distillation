"""Actual private routes/codec and warm-cache protocol; no model or GPU execution."""
import ast
import copy
import os
from pathlib import Path
import resource
import tempfile
import time
from types import SimpleNamespace as S

runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v4')
controller = __import__('baseline32k-large-grpo-native-body-replay-controller-v4')
root = __import__('baseline32k-large-grpo-native-body-replay-root-v4')
require = runtime.require

def rejects(function):
    try:function()
    except ValueError:return
    raise AssertionError('Protected mutation accepted')

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {45},'CPU45 only')
    start = time.monotonic()
    fixture = root.fixture();runtime.write(runtime.FIXTURE,fixture)
    require(runtime.engine_options() == runtime.prior.engine_options(),'Engine and native arithmetic unchanged')
    for name in ('install','uninstall','check_fixture'):
        require(getattr(runtime,name).__code__ is getattr(runtime.prior,name).__code__
            and getattr(runtime,name).__globals__ is vars(runtime),'Exact native-executed callback/private fixture route')
    for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
        require(getattr(controller,name).__code__ is getattr(controller.prior,name).__code__
            and getattr(controller,name).__globals__ is vars(controller),'Exact native-executed controller route')
    require(controller.runtime is runtime and root.runtime is runtime and root.controller is controller,
        'All actual route namespaces bind version4')
    code = root.prior.admit.__code__
    require(root.admit.__code__.co_code == code.co_code
        and sum(a != b for a,b in zip(code.co_consts,root.admit.__code__.co_consts)) == 3,
        'Root admission bytecode unchanged; only review/job/manifest version strings')
    site = runtime.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    tree = ast.parse((site/'entrypoints/llm.py').read_bytes())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == 'LLM')
    reset = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == 'reset_prefix_cache')
    require([n.arg for n in reset.args.args] == ['self','reset_running_requests','reset_connector']
        and any(isinstance(n,ast.Return) for n in reset.body),'Actual native prefix-cache reset signature/result')
    plan = dict(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        gpus=list(range(6)),active_model_gpu=5,cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        source_sha256={str(controller.ENTRY):runtime.sha(controller.ENTRY),
            str(Path(runtime.__file__).resolve()):runtime.sha(runtime.__file__),str(runtime.FIXTURE):runtime.sha(runtime.FIXTURE)})
    controller.validate(plan)
    for key in runtime.operation():
        wrong = copy.deepcopy(plan);wrong['operation'][key] = 'MUTATED'
        rejects(lambda:controller.validate(wrong))
    for key in ('controller','fixture','gpus','active_model_gpu','cpu_threads','worker_threads','max_ram_gib','timeout_seconds'):
        wrong = copy.deepcopy(plan);wrong[key] = None
        rejects(lambda:controller.validate(wrong))
    wrong = copy.deepcopy(fixture);wrong['prompt_token_ids'][0] += 1
    rejects(lambda:runtime.check_fixture(wrong))
    require(runtime.hashlib.sha256(runtime.json.dumps(fixture['prompt_token_ids'][:1240],separators=(',',':')).encode()).hexdigest()
        == runtime.operation()['warm_prompt_sha256'],'Exact earned warm prefix identity')
    paths = []
    for score,reset_ok in ((-.20557081699371338,True),(-.22893142700195312,True),(None,True),(None,False)):
        events = []
        with tempfile.TemporaryDirectory(prefix='body-warm-CPUproof-') as temp:
            out = Path(temp)
            class Engine:
                def __init__(self,**kwargs):
                    require(kwargs == runtime.engine_options(),'Exact actual kwargs');events.append('constructor')
                    self.llm_engine = S(engine_core=S(shutdown=lambda timeout:events.append('shutdown')))
                def reset_prefix_cache(self):events.append('reset');return reset_ok
                def generate(self,prompts,params,use_tqdm):
                    require(not use_tqdm and params == dict(temperature=1,top_p=1,top_k=0,max_tokens=1,logprobs=0),
                        'Unforced native minimum one-token sampling')
                    if 'warm' not in events:
                        require(prompts == [{'prompt_token_ids':fixture['prompt_token_ids'][:1240]}],'Exact warm prompt only')
                        events.append('warm');return [S(outputs=[S(token_ids=[7])])]
                    require(prompts == [{'prompt_token_ids':fixture['prompt_token_ids']}],'Exact target prefix')
                    events.append('target')
                    if score is None:raise ValueError('Intentional terminal exception')
                    runtime.write(out/'native-body-witness.json',dict(native_q=score,
                        postsoftcap_sampler_logits_sha256=fixture['historical_native_postsoftcap_sampler_logits_sha256'],
                        final_chunk_computed_tokens=1232,final_chunk_scheduled_tokens=378))
                    return [S(outputs=[S(token_ids=[8])])]
                def collective_rpc(self,function,timeout,args=()):
                    if function is runtime.install:
                        require(args[0]['fixture'] == fixture,'Actual version4 callback fixture');events.append('install')
                        return [dict(installed=True)]
                    require(function is runtime.uninstall,'Only actual restoration');events.append('uninstall')
                    return [dict(restored_original_sample=True,observations=1)]
            if score is None:rejects(lambda:runtime.run_native(out,fixture,Engine,lambda **kwargs:kwargs))
            else:
                result = runtime.run_native(out,fixture,Engine,lambda **kwargs:kwargs)
                require(result['historical_q_reproduced'] == (score == -.20557081699371338)
                    and result['optimizer_steps'] == result['new_rollouts'] == result['complete_cycles'] == 0,
                    'Both terminal decisions preserve original no-update scope')
            expected = ['constructor','reset','warm','install','target','uninstall','shutdown'] if reset_ok else ['constructor','reset','shutdown']
            require(events == expected,'Exact warm/reset/install/target/restore lifecycle')
            paths.append(events)
    # Actual installed codec roundtrip tests the new cloned callback's module identity.
    import torch
    require(not torch.cuda.is_initialized(),'CPU codec proof cannot initialize CUDA')
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    old = os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION')
    os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION'] = '1'
    try:
        wire = (0,1,'collective_rpc',(runtime.install,30,({'fixture':fixture,'output':'/not-executed'},),None))
        buffers = MsgpackEncoder().encode(wire)
        decoded = MsgpackDecoder().decode(buffers)
        require(decoded[3][0] is runtime.install and decoded[3][2][0]['fixture'] == fixture,
            'Actual native decoder binds exact new private callback and complete fixture')
    finally:
        if old is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION'] = old
    require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 2*2**30,
        'CPU-only codec proof within actual2GiB RSS')
    value = dict(passed=True,checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,CPU_affinity=[45],
        GPU_framework_calls=0,CUDA_initialized=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        native_v3_callback_and_controller_code_identity=True,actual_native_cache_reset_source_verified=True,
        actual_native_Msgpack_cloned_callback_roundtrip=True,warm_prompt_identity_verified=True,
        actual_terminal_protocol_paths=paths,protected_plan_mutations=len(runtime.operation())+8,
        protocol_facades_are_not_cache_or_q_measurements=True,numerical_qualified=False,training_quality_qualified=False,
        earned_cold_control=dict(path=str(root.COLD/'worker/native-body-witness.json'),sha256=runtime.sha(root.COLD/'worker/native-body-witness.json')),
        source_sha256={str(path):runtime.sha(path) for path in (Path(__file__).resolve(),Path(runtime.__file__).resolve(),
            controller.ENTRY,Path(root.__file__).resolve(),site/'entrypoints/llm.py',site/'v1/serial_utils.py')})
    runtime.write(root.PROOF,value)
    print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=value['actual_seconds'])))

if __name__ == '__main__':main()
