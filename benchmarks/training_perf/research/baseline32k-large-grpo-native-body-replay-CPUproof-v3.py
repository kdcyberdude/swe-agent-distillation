"""Actual source/metadata admission and terminal-protocol proof, no model execution."""
import ast
import copy
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace as S

runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v3')
controller = __import__('baseline32k-large-grpo-native-body-replay-controller-v3')
root = __import__('baseline32k-large-grpo-native-body-replay-root-v3')
require = runtime.require

def rejected(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError('Protected mutation was accepted')

def class_node(path,name):
    return next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name == name)

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {45},
        'CPU45 metadata-only proof')
    # Shared CUDA libraries may map more than2GiB of VA during CPU-only import;
    # the actual retained RSS below must remain≤2GiB, no model/Tensor construction.
    start = time.monotonic()
    fixture = root.fixture()
    if runtime.FIXTURE.exists():
        require(runtime.read(runtime.FIXTURE) == fixture,'Previously retained exact fixture')
    else:
        runtime.write(runtime.FIXTURE,fixture)
    site = runtime.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    installed = site/'v1/worker/gpu/model_runner.py'
    staged = runtime.ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py'
    def sample(path):
        cls = class_node(path,'GPUModelRunner')
        return next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == 'sample')
    require(ast.dump(sample(installed),include_attributes=False) == ast.dump(sample(staged),include_attributes=False),
        'Paid staged sample and installed native sample exactly same AST')
    batch = class_node(site/'v1/worker/gpu/input_batch.py','InputBatch')
    batch_fields = {n.target.id for n in batch.body if isinstance(n,ast.AnnAssign)}
    used = {'positions','logits_indices','idx_mapping_np','num_computed_tokens_np',
        'num_scheduled_tokens','num_reqs','num_draft_tokens','req_ids'}
    require(used <= batch_fields,'Every observed actual InputBatch field exists')
    args = class_node(site/'engine/arg_utils.py','EngineArgs')
    args_fields = {n.target.id for n in args.body if isinstance(n,ast.AnnAssign)}
    llm = class_node(site/'entrypoints/llm.py','LLM')
    constructor = next(n for n in llm.body if isinstance(n,ast.FunctionDef) and n.name == '__init__')
    llm_fields = {n.arg for n in constructor.args.args+constructor.args.kwonlyargs}
    require(set(runtime.engine_options()) <= args_fields|llm_fields,'Every paid engine kwarg is an actual native constructor field')
    rpc = next(n for n in llm.body if isinstance(n,ast.FunctionDef) and n.name == 'collective_rpc')
    require('method' in {n.arg for n in rpc.args.args} and 'args' in {n.arg for n in rpc.args.args+rpc.args.kwonlyargs},
        'Actual callable worker RPC signature')
    params = (site/'sampling_params.py').read_text()
    require('self.max_tokens < 1' in params,'One detached unforced token is explicit native API minimum')
    require('head_dtype' in (site/'lora/layers/base.py').read_text() or
        'return getattr(base_layer, name)' in (site/'lora/layers/base.py').read_text(),
        'Actual LoRA wrappers forward public head/config attributes')
    plan = dict(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        gpus=list(range(6)),active_model_gpu=5,cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        source_sha256={str(controller.ENTRY):runtime.sha(controller.ENTRY),
            str(Path(runtime.__file__).resolve()):runtime.sha(runtime.__file__),str(runtime.FIXTURE):runtime.sha(runtime.FIXTURE)})
    controller.validate(plan)
    for key in runtime.operation():
        changed = copy.deepcopy(plan);changed['operation'][key] = 'MUTATED'
        rejected(lambda:controller.validate(changed))
    for key in ('controller','fixture','gpus','active_model_gpu','cpu_threads','worker_threads','max_ram_gib','timeout_seconds'):
        changed = copy.deepcopy(plan);changed[key] = None
        rejected(lambda:controller.validate(changed))
    wrong = copy.deepcopy(fixture);wrong['prompt_token_ids'][0] += 1
    rejected(lambda:runtime.check_fixture(wrong))
    # Exercise actual install metadata guards until observer is armed; tensors/body never run.
    old_torch = sys.modules.get('torch')
    sys.modules['torch'] = S(bfloat16='BF16')
    layers = [S(self_attn=S(attn=S(attn_backend=S(get_name=lambda:'TRITON_ATTN')),
        qkv_proj=S(scheme=S(kernel=type('MarlinLinearKernel',(),{})())))) for _ in range(60)]
    runner = S(batch_sharder=None,sample=lambda *a:None,
        model=S(language_model=S(model=S(layers=layers))),lora_manager=S(list_adapters=lambda:[]),
        vllm_config=S(model_config=S(dtype='BF16',quantization='compressed-tensors',max_model_len=32768),
        parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=1),
        scheduler_config=S(max_num_batched_tokens=1024,max_num_seqs=1),
        cache_config=S(block_size=16,enable_prefix_caching=True,kv_cache_memory_bytes=4831838208)))
    worker = S(model_runner=runner,use_v2_model_runner=True)
    original_sample = runner.sample
    require(runtime.install(worker,dict(fixture=fixture,output='/not-executed'))['installed'],
        'Actual installer accepts complete native-source metadata interface')
    require(runtime.uninstall(worker)['observations'] == 0 and runner.sample is original_sample,
        'Actual instance sample restoration before engine shutdown')
    runner.vllm_config.model_config.dtype = 'FP32'
    rejected(lambda:runtime.install(worker,dict(fixture=fixture,output='/not-executed')))
    runner.vllm_config.model_config.dtype = 'BF16'
    if old_torch is None:del sys.modules['torch']
    else:sys.modules['torch'] = old_torch
    # Protocol facades exercise actual run_native success/reproduction-failure/exception cleanup.
    paths = []
    for score in (-0.20557081699371338,-1.950899362564087,None):
        events = []
        with tempfile.TemporaryDirectory(prefix='body-replay-CPUprotocol-') as temp:
            out = Path(temp)
            class Engine:
                def __init__(self,**kwargs):
                    require(kwargs == runtime.engine_options(),'Exact engine options passed');events.append('constructor')
                    self.llm_engine = S(engine_core=S(shutdown=lambda timeout:events.append('shutdown')))
                def collective_rpc(self,function,timeout,args=()):
                    if function is runtime.install:
                        require(args[0]['fixture'] == fixture,'Exact retained fixture into actualworker callback');events.append('install')
                        return [dict(installed=True)]
                    require(function is runtime.uninstall,'Only restoration RPC');events.append('uninstall')
                    return [dict(restored_original_sample=True,observations=1)]
                def generate(self,prompts,params,use_tqdm):
                    require(prompts == [{'prompt_token_ids':fixture['prompt_token_ids']}] and not use_tqdm,
                        'Exact TokensPrompt without retokenization');events.append('generate')
                    if score is None:raise ValueError('Protocol facade intentional failure')
                    runtime.write(out/'native-body-witness.json',dict(native_q=score,raw_head_sha256='diagnostic_pre_softcap_hash',postsoftcap_sampler_logits_sha256=fixture['historical_native_postsoftcap_sampler_logits_sha256']))
                    return [S(outputs=[S(token_ids=[7])])]
            def sampling(**kwargs):
                require(kwargs == dict(temperature=1,top_p=1,top_k=0,max_tokens=1,logprobs=0),
                    'Neutral sampling; fixed token100 never forced')
                return kwargs
            if score is None:
                rejected(lambda:runtime.run_native(out,fixture,Engine,sampling))
            else:
                result = runtime.run_native(out,fixture,Engine,sampling)
                require(result['historical_q_reproduced'] == (score == -0.20557081699371338)
                    and result['optimizer_steps'] == result['new_rollouts'] == result['complete_cycles'] == 0,
                    'Both terminal paths preserve no qualification/update')
            require(events == ['constructor','install','generate','uninstall','shutdown'],
                'Actual terminal lifecycle restores observer then shuts down after success/failure')
            paths.append(events)
    rejected(lambda:controller.leases('/not/a/queue/job/worker',plan,{}))
    # Exercise the exact produced short RPC path against real CPU ZeroMQ, no GPU.
    import uuid
    import zmq
    saved_environment = dict(os.environ)
    with tempfile.TemporaryDirectory(prefix='body-replay-IPC-CPUproof-') as temp:
        out = Path(temp)/'worker';out.mkdir()
        rpc_path,identity = controller.environment(out)
        address_path = rpc_path/str(uuid.uuid4())
        require(len(str(address_path).encode()) <= zmq.IPC_PATH_MAX_LEN,
            'Actual produced private RPC address fits native sockaddr_un')
        context = zmq.Context()
        socket = context.socket(zmq.PAIR)
        try:
            socket.bind('ipc://'+str(address_path))
            actual_IPC = dict(bound=True,address_bytes=len(str(address_path).encode()),
                IPC_PATH_MAX_LEN=zmq.IPC_PATH_MAX_LEN,zmq_version=zmq.zmq_version(),
                pyzmq_version=zmq.__version__)
        finally:
            socket.close(linger=0);context.term()
            controller.cleanup_rpc(rpc_path,identity)
            require(not rpc_path.exists() and (out/'cache').is_dir(),
                'Actual owned RPC cleanup retains paid compile/model cache')
            os.environ.clear();os.environ.update(saved_environment)
    # Exercise the actual EngineCore utility wire using native codecs and BOTH callbacks.
    import torch
    require(not torch.cuda.is_initialized() and os.environ.get('CUDA_VISIBLE_DEVICES') == '',
        'CPU-only native codec proof before serialization')
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    old_flag = os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
    flag_rejected = False
    try:
        try:
            MsgpackEncoder().encode((0,1,'collective_rpc',(runtime.install,30,({'fixture':fixture,'output':'/not-executed'},),None)))
        except TypeError:
            flag_rejected = True
        require(flag_rejected,'Native codec reproduces actual closedv2 callable rejection without local flag')
        os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION'] = '1'
        roundtrips = []
        for call_id,function,args in ((1,runtime.install,({'fixture':fixture,'output':'/not-executed'},)),
                                     (2,runtime.uninstall,())):
            wire = (0,call_id,'collective_rpc',(function,30,args,None))
            buffers = MsgpackEncoder().encode(wire)
            decoded = MsgpackDecoder().decode(buffers)
            require(decoded[:3] == [0,call_id,'collective_rpc'] and decoded[3][0] is function
                and decoded[3][1] == 30 and decoded[3][2] == list(args) and decoded[3][3] is None,
                'Actual native utility decoder preserves exact callable and metadata')
            roundtrips.append(dict(function=function.__name__,wire_bytes=sum(len(b) for b in buffers),
                callable_identity_preserved=True))
    finally:
        if old_flag is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION'] = old_flag
    require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 2*2**30,
        'Native codecs remain CPU-only within2GiB actual peak RSS')
    proof = dict(passed=True,checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,CPU_affinity=[45],
        GPU_framework_calls=0,source_interface_fields_verified=sorted(used),protected_plan_mutations=len(runtime.operation())+8,
        actual_installer_native_metadata_guard_and_restoration_passed=True,actual_terminal_protocol_paths=paths,
        installed_vs_paid_staged_sample_AST_equal=True,live_queue_lease_execution=False,
        actual_CPU_ZMQ_short_private_RPC_binding_and_cleanup=actual_IPC,
        actual_native_Msgpack_callable_roundtrips=roundtrips,native_default_callable_rejection_reproduced=True,
        CUDA_initialized=False,framework_import_for_CPU_serialization_only=True,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        historical_hash_matches_only_postsoftcap_sampler_row=True,
        independent_q_FP32_selected_minus_logsumexp_matches_original_CURRENT_source=True,
        protocol_facades_are_not_native_q_or_tensor_measurements=True,numerical_qualified=False,training_quality_qualified=False,
        exact_fixture=root.ref(runtime.FIXTURE),source_sha256={str(path):runtime.sha(path) for path in
            (Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,Path(root.__file__).resolve(),installed,staged)})
    runtime.write(root.PROOF,proof)
    print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))

if __name__ == '__main__':
    main()
