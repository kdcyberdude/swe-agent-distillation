"""Bounded CPU descriptor proof. No framework/GPU or represented data read."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from types import ModuleType, SimpleNamespace as NS

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'grpo31-original-M1-capture-next-resume-20261011-'
CORE = HERE / (PREFIX + 'core-v1.py')
MODEL = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py'
RUNNER = ROOT / 'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py'
ROUTE = HERE / 'grpo31-resident-decode-calibration-resume-20261011-startup-route-v1.py'
reads = {}
gates = {}
negatives = []


def read(path):
    size = path.stat().st_size
    assert size <= 2097152
    raw = path.read_bytes()
    reads[str(path)] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    assert sum(pin['bytes'] for pin in reads.values()) <= 33554432
    return raw


def check(name, ok):
    assert ok, name
    gates[name] = True


def reject(name, fn):
    try:
        fn()
    except (ValueError, KeyError, AttributeError, RuntimeError):
        negatives.append(name)
    else:
        raise AssertionError(name)


class Tensor:
    next_pointer = 100
    def __init__(self, shape, dtype, device, flag=None):
        self.shape = shape; self.dtype = dtype; self.device = device; self.flag = flag
        self.tag = 'UNINITIALIZED_SYNTHETIC_DESCRIPTOR'
        Tensor.next_pointer += 1; self.pointer = Tensor.next_pointer
    def numel(self):
        result = 1
        for value in self.shape: result *= value
        return result
    def element_size(self): return 2 if self.dtype == 'BF16' else 4
    def is_contiguous(self): return True
    def data_ptr(self): return self.pointer
    def zero_(self): self.flag = 0; return self
    def item(self): return self.flag
    def detach(self): return self
    def view(self, dtype): return self
    def cpu(self): return self
    def numpy(self): return self
    def tobytes(self): return bytes(self.numel() * self.element_size())


def main():
    resource.setrlimit(resource.RLIMIT_AS, (1073741824, 1073741824))
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    core = ModuleType('_M1_source_proof'); core.__file__ = str(CORE)
    exec(compile(read(CORE), str(CORE), 'exec'), vars(core))
    route = ModuleType('_M1_route_proof'); route.__file__ = str(ROUTE)
    exec(compile(read(ROUTE), str(ROUTE), 'exec'), vars(route))
    read(RUNNER)
    private = route.private_runner_tree()
    transformed = core.runner_tree(private)
    compile(transformed, str(RUNNER) + ':M1_proof', 'exec')
    model_raw = read(MODEL); transformed_mlp = core.mlp_tree(model_raw)
    compile(transformed_mlp, str(MODEL) + ':M1_proof', 'exec')
    check('whole_native_MLP_and_private_runner_inverses', True)
    check('disabled_path_needs_no_backend_or_source', core.install(enabled=False) is None)
    reject('nonboolean_optin', lambda: core.install(enabled='true'))
    kernel_path = HERE / (PREFIX + 'copy-kernel-v1.py'); kernel_raw = read(kernel_path)
    kernel_ast = ast.parse(kernel_raw)
    fn = next(n for n in kernel_ast.body if isinstance(n, ast.FunctionDef))
    conditional = fn.body[0]
    check('copy_source_one_CTA_flag_branch_after_both_copies', isinstance(conditional, ast.If)
          and ast.unparse(conditional.test) == 'tl.load(Valid) == 0'
          and ast.unparse(conditional.body[-2]) == 'tl.debug_barrier()'
          and ast.unparse(conditional.body[-1]) == 'tl.store(Valid, 1)')
    # Mock only the new CUDA copy primitive. All core dispatch/state/guards are real.
    copy_calls = []
    class CopyKernel:
        def __getitem__(self, grid):
            assert grid == (1,)
            def call(x, y, sx, sy, valid, nx, ny, **kwargs):
                assert (nx, ny) in core.SHAPES
                copy_calls.append(valid.flag)
                if valid.flag == 0:
                    sx.tag = x.tag; sy.tag = y.tag; valid.flag = 1
            return call
    triton = ModuleType('triton'); triton.jit = lambda fn: CopyKernel()
    tl = ModuleType('triton.language'); tl.constexpr = object()
    triton.language = tl
    saved_modules = {key: sys.modules.get(key) for key in ('triton', 'triton.language')}
    sys.modules.update({'triton': triton, 'triton.language': tl})
    device = NS(type='cuda', index=0)
    ops = NS()
    class Library:
        def __init__(self, namespace, kind):
            assert kind == 'DEF'; self.namespace = namespace
            setattr(ops, namespace, NS())
        def define(self, schema): self.schema = schema
        def impl(self, name, fn, dispatch_key):
            assert dispatch_key == 'CUDA'; setattr(getattr(ops, self.namespace), name, fn)
    joins = []
    stream = NS(cuda_stream=777)
    torch = NS(Tensor=Tensor, bfloat16='BF16', int32='I32', uint8='U8', ops=ops,
        library=NS(Library=Library, register_fake=lambda name: lambda fn: fn),
        empty=lambda shape, dtype, device: Tensor(shape, dtype, device),
        ones=lambda shape, dtype, device: Tensor(shape, dtype, device, 1),
        cuda=NS(current_stream=lambda dev: stream, synchronize=lambda dev: joins.append(dev)))
    native_mlp = next(n for n in ast.parse(model_raw).body if isinstance(n, ast.ClassDef) and n.name == 'Gemma4MLP')
    forward = copy.deepcopy(next(n for n in native_mlp.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'))
    class_tree = ast.ClassDef(name='Gemma4MLP', bases=[], keywords=[], body=[forward], decorator_list=[])
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[class_tree], type_ignores=[])), str(MODEL), 'exec'), namespace)
    Kernel = type('MarlinLinearKernel', (), {'__module__': 'vllm.model_executor.kernels.linear.mixed_precision.marlin'})
    native_calls = []
    class Projection:
        def __init__(self, K, N, name):
            self.name = name; self.N = N; self.base_layer = self
            kernel = Kernel(); kernel.config = NS(partition_weight_shape=(K, N), act_type='BF16')
            kernel.w_q_name = 'q'; kernel.w_s_name = 'scales'; kernel.workspace = Tensor((1,), 'I32', device)
            self.scheme = NS(kernel=kernel, num_bits=4, group_size=32, symmetric=True)
            self.q = Tensor((K//16, N*2), 'I32', device)
            self.scales = Tensor((K//32, N), 'BF16', device)
        def __call__(self, x):
            native_calls.append(self.name)
            result = Tensor((x.shape[0], self.N), 'BF16', device); result.tag = self.name + ':' + x.tag
            return result, None
    mlp = namespace['Gemma4MLP']()
    mlp.gate_up_proj = Projection(5376,43008,'native_gate_up')
    mlp.down_proj = Projection(21504,5376,'native_down')
    def activation(x):
        native_calls.append('native_activation')
        y = Tensor((x.shape[0],21504),'BF16',device); y.tag='native_activation:'+x.tag; return y
    mlp.act_fn = activation
    identity = dict(pid=os.getpid(), start_ticks=42, boot_id='synthetic-boot', invocation_id='synthetic-unit',
                    cgroup='synthetic-cgroup', policy_version='base', selected_layer=5)
    runner = NS(_grpo31_resident_decode_startup_metadata=identity, device=device,
        vllm_config=NS(parallel_config=NS(tensor_parallel_size=1,pipeline_parallel_size=1),
                       model_config=NS(max_model_len=32768), scheduler_config=NS(max_num_seqs=1)),
        lora_manager=NS(list_adapters=lambda: []), model=NS(language_model=NS(model=NS(start_layer=0,end_layer=60,
        layers=[NS(mlp=mlp) for _ in range(60)]))), _grpo_request_id_v5='synthetic-native-request')
    request = dict(phase='ACTING',episode='K6',native_request_id=runner._grpo_request_id_v5,
        policy_version='base', rendered_prompt_ids_sha256='a'*64, body_sha256='b'*64,
        root_runtime_authority={'SYNTHETIC_ONLY': True}, resident_identity={key:identity[key] for key in
            ('pid','start_ticks','boot_id','invocation_id','cgroup')},
        prepared_token_witness=dict(native_request_id=runner._grpo_request_id_v5,
            token_id=123,position=400,model_step=2,source_join={'SYNTHETIC_ONLY':True}))
    exports = []
    prep = dict(schema='grpo31_original_M1_capture_source_preparation_v1', default_off=True,
        native_model_source=str(MODEL), native_kernel_class=Kernel.__module__+'.'+Kernel.__name__,
        source_sha256={str(MODEL):reads[str(MODEL)]['sha256'],str(kernel_path):reads[str(kernel_path)]['sha256']})
    try:
        state = core.install(runner, torch, enabled=True, preparation=prep,
            authorize_request=lambda *args: copy.deepcopy(request), export_once=lambda raw, meta: exports.append((len(raw),meta)) or 'synthetic-export')
        descriptor = type('Descriptor', (), {})()
        descriptor.cg_mode=NS(name='FULL'); descriptor.num_tokens=1; descriptor.num_reqs=1
        descriptor.num_active_loras=0; descriptor.num_ubatches=1
        batch = NS(num_tokens=1,num_tokens_after_padding=1,req_ids=[runner._grpo_request_id_v5])
        runner.cudagraph_manager=NS(graphs={descriptor:object()})
        x=Tensor((1,5376),'BF16',device);x.tag='SYNTHETIC_REAL_REPLAY_DESCRIPTOR'
        core.prepare(runner,batch,descriptor,True); mlp.forward(x)
        check('dummy_disarmed_no_export', state['status']=='installed_disarmed' and not exports
              and all(t.tag=='UNINITIALIZED_SYNTHETIC_DESCRIPTOR' for t in state['buffers']))
        descriptor.num_tokens=2;core.prepare(runner,batch,descriptor,False)
        check('unsupported_padding_observed_without_scheduler_change',state['status']=='installed_disarmed')
        descriptor.num_tokens=1
        request['native_request_id']='wrong'
        reject('wrong_root_request', lambda:core.prepare(runner,batch,descriptor,False))
        request['native_request_id']=runner._grpo_request_id_v5
        request['resident_identity']['boot_id']='wrong'
        reject('wrong_resident_generation',lambda:core.prepare(runner,batch,descriptor,False))
        request['resident_identity']['boot_id']=identity['boot_id']
        request['prepared_token_witness']['position']=-1
        reject('invalid_prepared_token_position',lambda:core.prepare(runner,batch,descriptor,False))
        request['prepared_token_witness']['position']=400
        core.prepare(runner,batch,descriptor,False)
        pending=state['pending']; graph=pending['graph']
        runner.cudagraph_manager.graphs[descriptor]=object()
        reject('graph_generation_changed',lambda:core.finish(runner,batch,descriptor,False))
        runner.cudagraph_manager.graphs[descriptor]=graph
        reject('dummy_postreplay',lambda:core.finish(runner,batch,descriptor,True))
        stream.cuda_stream=778
        reject('stream_changed',lambda:core.finish(runner,batch,descriptor,False))
        stream.cuda_stream=777
        reject('batch_changed',lambda:core.finish(runner,copy.copy(batch),descriptor,False))
        # Simulate actual graph execution by invoking the exact transformed MLP.
        native_calls.clear(); mlp.forward(x)
        check('native_forward_activation_down_order_unchanged',native_calls==['native_gate_up','native_activation','native_down'])
        core.finish(runner,batch,descriptor,False)
        check('two_copy_flags_before_once_export_and_fan_in',len(exports)==1 and exports[0][0]<=core.CAP and len(joins)==1
              and state['status']=='exported_once' and [f.flag for f in state['flags']]==[1,1])
        saved_tags=[t.tag for t in state['buffers']];x.tag='LATER_SYNTHETIC_REPLAY';mlp.forward(x)
        core.prepare(runner,batch,descriptor,False);core.finish(runner,batch,descriptor,False)
        check('immutable_graph_binding_no_repeat_copy_or_export',len(exports)==1 and saved_tags==[t.tag for t in state['buffers']])
        # A separate synthetic failed replay retains the graph resources and has no export.
        state['status']='armed_real_M1';state['pending']=pending
        state['flags'][0].flag=1;state['flags'][1].flag=0
        reject('missing_down_copy_completion',lambda:core.finish(runner,batch,descriptor,False))
        check('failed_join_or_copy_retains_buffers_library_native_binding',state['status']=='checking_once'
              and state['library'] is not None and runner._grpo31_M1_capture is state and len(state['buffers'])==4)
        state['status']='armed_real_M1'
        original_join=torch.cuda.synchronize
        def failed_join(dev):raise RuntimeError('synthetic fan-in failure')
        torch.cuda.synchronize=failed_join
        try:
            reject('failed_device_fan_in',lambda:core.finish(runner,batch,descriptor,False))
            check('failed_fan_in_prevents_payload_and_repeat_export',state['status']=='checking_once' and len(exports)==1
                  and len(state['buffers'])==4 and state['library'] is not None)
        finally:torch.cuda.synchronize=original_join
    finally:
        for key,value in saved_modules.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key]=value
    result=dict(schema='grpo31_original_M1_capture_source_proof_v1',passed=True,source_review_passed=True,
        blockers=[],gates=gates,negative_controls=negatives,source_pins=reads,
        scope='CPU source/descriptor proof; fake new copy primitive and synthetic bytes; no actual operands or compiler/graph execution',
        actual_framework_imports=0,actual_GPU_calls=0,actual_request_captured=False,calibration_eligible=False,
        root_request_export_assembly_binding_held=True,actual_compiler_and_graph_copy_coverage_held=True,
        qualification=dict(numerical=False,training_quality=False,whole_cycle=False,performance_gain=False))
    output=HERE/(PREFIX+'proof-v1.json')
    with output.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),read_bytes=sum(p['bytes'] for p in reads.values()))))


if __name__=='__main__':main()
