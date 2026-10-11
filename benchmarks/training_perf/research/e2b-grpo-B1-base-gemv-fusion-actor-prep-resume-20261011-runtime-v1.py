"""Private classic worker extension; imported only by a root-admitted fresh actor."""
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BINDING = HERE / 'e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-binding-v1.py'
BINDING_SHA = '4884c1fb8e0e88e2188942d06def5445c24b4ffcecbd032b274ced49612a6163'
GRAPH = HERE / 'e2b_decode_graph_actor_runtime_v2_resume_20261008.py'
GRAPH_SHA = '450fbeee244f857d080867def295cb972f834cc30b6d17e263fbda5b48d91bcc'
_BINDING = None
_ARM = None
INSTALLED = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm'
BACKENDS = {
    'v1/worker/worker_base.py': '4a1a5266b912fe97991d8dc89d92b923990da9f6cb4b817d00d52e9c0d26dd7c',
    'v1/worker/gpu_worker.py': '6994436e4547c0996ab555b3e814e8ccea26b650dfc1b378b97d640745309347',
    'v1/worker/gpu_model_runner.py': '87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51',
    'lora/ops/triton_ops/lora_expand_op.py': 'caa1b9dcfc877af1d95fdbe8302efedfb061c3c63709897a4d905264e5464005',
    'lora/punica_wrapper/punica_gpu.py': '7ddedad89b6721751012af6f72bd85d0f8e2f6e9b288fc1909b08a732c360919',
}
BACKENDS.update({'model_executor/layers/linear.py': '094fdf956c35bcfcb44b924a4ff60bb1768285963e4e1ae27f3022dd7e1e852d', 'lora/layers/base_linear.py': '11929fcd89bef08ca7e1e672cf6063c718bce4ba02a2fb8254dada7793a6c5f3', 'lora/layers/column_parallel_linear.py': '317e651f98f461da3037853d7970297e19f1423a1f04dd14cb151f4ece8a028d', 'lora/ops/triton_ops/lora_kernel_metadata.py': '7669eeeb491e89df7ef4ff050a79d3934ce7a63b146fe93239f081d176c68881', 'lora/ops/triton_ops/lora_shrink_op.py': '036dfc7f2216de0e9e5da12698fa9c921d076cbc2fda053409ff94a2c4779fa4'})


def require(ok, message):
    if not ok: raise ValueError(message)


def bootstrap():
    global _BINDING, _ARM
    require(os.environ.get('VLLM_USE_V2_MODEL_RUNNER') == '0', 'Explicit classic GPUModelRunner required')
    path = Path(os.environ['E2B_PRIVATE_EXPAND_PLAN'])
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink() and path.stat().st_size <= 2**21, 'Exact bounded fresh arm plan')
    plan = json.loads(path.read_bytes()); _ARM = os.environ.get('E2B_PRIVATE_EXPAND_ARM')
    require(plan['schema'] == 'e2b_decode_graph_actor_plan_v1' and plan['private_expand_schema'] == 'e2b_private_registered_expand_arm_v1'
        and plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['expand_arm'] == _ARM
        and _ARM in ('native','candidate') and plan['graph_arm'] == 'graph', 'Explicit native/candidate graph1 arm')
    require(os.environ.get('E2B_DECODE_GRAPH_ARM') == 'graph' and os.environ.get('CUDA_VISIBLE_DEVICES') == 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'Original graph/GPU0 environment')
    for source,digest in ((BINDING,BINDING_SHA),(GRAPH,GRAPH_SHA),(Path(__file__),plan['source_sha256'][str(Path(__file__))])):
        require(hashlib.sha256(source.read_bytes()).hexdigest() == digest, 'Immutable actor provider source')
    for relative,digest in BACKENDS.items():
        source=INSTALLED/relative
        require(plan['source_sha256'][str(source)] == digest and hashlib.sha256(source.read_bytes()).hexdigest() == digest,
            'Exact installed classic/native/Punica source')
    require(plan['current_root_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'Fresh actor current boot authority')
    _BINDING = ModuleType('_e2b_B1_actor_binding_v1'); _BINDING.__file__ = str(BINDING)
    sys.modules[_BINDING.__name__]=_BINDING
    exec(compile(BINDING.read_bytes(),str(BINDING),'exec'),vars(_BINDING))
    # The original extension installs passive graph/profile-return observers.
    # WorkerWrapperBase imports this extension before GPUWorker.init_device.
    graph = importlib.import_module('e2b_decode_graph_actor_runtime_v2_resume_20261008')
    require(Path(graph.__file__).resolve() == GRAPH, 'Exact original observer module origin')
    if _ARM == 'candidate':
        runner_module = importlib.import_module('vllm.v1.worker.gpu_model_runner')
        GPUModelRunner = runner_module.GPUModelRunner
        native = importlib.import_module('vllm.lora.ops.triton_ops.lora_expand_op')
        punica = importlib.import_module('vllm.lora.punica_wrapper.punica_gpu')
        for module,relative in ((runner_module,'v1/worker/gpu_model_runner.py'),(native,'lora/ops/triton_ops/lora_expand_op.py'),
                (punica,'lora/punica_wrapper/punica_gpu.py')):
            require(Path(module.__file__).resolve() == INSTALLED/relative, 'Exact loaded native/classic module origin')
        import torch
        def actual_post_device_capability():
            capability = torch.cuda.get_device_capability(0)
            require(capability == (12,0), 'Actual admitted SM120 device required')
            return capability
        _BINDING.arm_before_capture(GPUModelRunner,native,punica,enabled=True,capability_read=actual_post_device_capability,capture_operands=plan['fusion_phase']=='represented_operands')
    return graph.GraphActorWitness


def binding_report(runner):
    module=importlib.import_module('vllm.v1.worker.gpu_model_runner')
    require(Path(module.__file__).resolve()==INSTALLED/'v1/worker/gpu_model_runner.py' and type(runner) is module.GPUModelRunner,
        'Actual installed classic model runner')
    active=getattr(runner,'_e2b_expand_binding',None)
    if _ARM=='native':
        require(active is None and _BINDING._ACTIVE is None,'Native control unmodified')
        return dict(arm='native',installed=False,actual_classic_constructor_seen=True,immutable_until_process_exit=True,
            eligible_calls=0,native_fallback_calls=0,binding_sha256=BINDING_SHA,runtime_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    require(active is _BINDING._ACTIVE and active['library'] is not None,'Current registered binding lifetime')
    return dict(arm='candidate',installed=True,actual_classic_constructor_seen=True,immutable_until_process_exit=True,
        operator=_BINDING.NAMESPACE+'::'+_BINDING.OP,**active['counts'],capture_operands=active['capture_operands'],
        counter_scope=active['counter_scope'],retirement=active['retirement'],current_B_packing_and_GPU_slot_routing=True,
        native_shrink_and_packing_in_actor_timing=True,binding_sha256=BINDING_SHA,
        runtime_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(dict(status='DEFAULT_OFF_PRIVATE_CLASSIC_EXPAND_EXTENSION',GPU_calls=0)))
else:
    _Original = bootstrap()
    class PrivateB1GraphWitness(_Original):
        def e2b_decode_graph_head(self):
            result = super().e2b_decode_graph_head()
            if _ARM=='candidate':_BINDING.baseline()
            result['private_expand_binding'] = binding_report(self.model_runner)
            return result

        def e2b_take_distribution_witness(self,request_id):
            result = super().e2b_take_distribution_witness(request_id)
            if _ARM=='candidate':result['fusion_actual_operand_numerical']=_BINDING.numerical_gate()
            result['private_expand_binding'] = binding_report(self.model_runner)
            return result
