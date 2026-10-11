"""Q-only standalone native-IR RMS ablation; original training VJP stays held."""
import ast,hashlib,inspect,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v6')
HERE,ROOT=prior.HERE,prior.ROOT
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v9.json'
AP=HERE/'baseline32k-large-grpo-cycle-cost-screen-admitted-v9.json'
NATIVE_IR=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/ir/ops/layernorm.py'
ACTOR=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1TRAIN8REQUESTS7505E0BASE32KOCT11C/manifest.json'
CONTROL=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-parallel-wave-cost-screen-v6'

def operation():
    value=prior.operation()
    value.update(recipe='large_grpo_original_first_wave_standalone_native_IR_norm_q_diagnostic',
        norm_ablation='native_IR_rms_norm_forward_only_421_existing_hooks',
        backward_executed=False,gradient_AVG_executed=False,
        gradient_reduction='none_Q_only_diagnostic',
        derivative_qualification=False,original_training_forward_backward_held=True,
        head_attention_GEMM_residual_arithmetic_changed=False)
    return value

budget={900:300,880:280,830:240}
require_original=prior.require
require_original(all(prior.validate_plan.__code__.co_consts.count(value)==1 for value in budget),'Exact original bounded cost constants')
validator_code=prior.validate_plan.__code__.replace(co_consts=tuple(budget.get(value,value) if type(value) is int else value for value in prior.validate_plan.__code__.co_consts))
validate_plan=FunctionType(validator_code,dict(prior.validate_plan.__globals__,operation=operation),prior.validate_plan.__name__)
capacity_namespace=dict(prior.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name,value in prior.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is prior.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity_namespace['validate_plan']=validate_plan
capacity=SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
require,read,sha=capacity.require,capacity.read,capacity.sha
canonical_first=prior.canonical_first

def native_IR_function(torch):
    tree=ast.parse(NATIVE_IR.read_text())
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='rms_norm')
    require(len(node.decorator_list)==1 and ast.unparse(node.decorator_list[0])=='register_op','Exact installed native-IR RMS registration')
    node.decorator_list=[]
    namespace={'torch':torch,'Tensor':object}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(NATIVE_IR)+':original_native_body','exec'),namespace)
    return namespace['rms_norm']

def load(path,name):
    module=prior.load(path,name)
    if Path(path)==HERE/'grpo-fullcycle-root-default-20261011-norm-retirement-v1.py':
        original=inspect.getsource(module.create)
        before='value = original.eager_norm_fixed(part, weight, stem, eps)'
        after='value = _native_actor_rms(part, weight, eps)'
        guard="        if torch.is_grad_enabled():\n            raise ValueError('Q-only nativeIR RMS: original training VJP remains held')\n"
        require(original.count(before)==1 and original.count('    def forward(module, inputs):\n')==1,'One original standalone norm forward seam')
        revised=original.replace(before,after).replace('    def forward(module, inputs):\n','    def forward(module, inputs):\n'+guard)
        require(revised.replace(after,before).replace(guard,'')==original,'Exact norm create inverse; backward body unchanged and unreachable')
        namespace=dict(vars(module))
        exec(compile(ast.parse(revised),str(ENTRY)+':Q_only_native_IR_norm','exec'),namespace)
        factory=namespace['create']
        def create(torch,original,*,enabled=False):
            require(not torch.is_grad_enabled(),'NativeIR norm diagnostic runs only without gradients')
            factory.__globals__['_native_actor_rms']=native_IR_function(torch)
            return factory(torch,original,enabled=enabled)
        module.create=create
        module.original_create_source,module.revised_create_source=original,revised
        module.before_norm_call,module.after_norm_call,module.Q_guard=before,after,guard
        module.Q_guard_repair='Inherited embedding requires_grad flag allowed only under no_grad; gradient-enabled forward remains rejected.'
    return module

def write(path,value):
    leaf=Path(path).name
    if leaf.endswith('.parity.json'):
        rank=int(leaf.split('.',1)[0].removeprefix('rank'))
        control_path=CONTROL/'worker'/leaf;reference=read(control_path)
        require(value['positions']==reference['positions'] and value['behavior_logprobs']==reference['behavior_logprobs'],
            'Same original first-wave represented action positions and immutable behavior q')
        value=dict(value,norm_ablation=operation()['norm_ablation'],original_control_cost6=dict(
            path=str(control_path),sha256=sha(control_path),mean_abs_error=reference['mean_abs_error'],
            max_abs_error=reference['max_abs_error'],local_selected_call_parity_passed=reference['local_selected_call_parity_passed']),
            rank=rank,original_native_wave=0,original_K6_calls=128,original_K6_actions=93395,
            backward_steps=0,gradient_AVG_executed=False,full_learner_numerical_qualified=False)
    if leaf.endswith(('.screen.json','.result.json')):
        value=dict(value,scope='Standalone421 nativeIR RMS q/no-grad ablation only; head/attention/GEMM/residual unchanged. No full actor-body, training VJP, learner, cycle or MFU qualification.',
            backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,complete_cycles=0,
            actual_diagnostic_real_calls=6,actual_native_parallel_wave=0)
    if leaf=='summary.json':
        value=dict(value,learner_stage_completed=False,q_diagnostic_completed=value['passed'],
            learner_optimizer_steps=0,backward_steps=0,gradient_AVG_executed=False,
            physical_bandwidth_scope='All six exclusive cards during q/no-grad norm-localization only; original passive counter edges remain unknown.',
            board_scope='All six exclusive cards during actual q diagnostic wall time.')
    capacity.write(path,value)

parity_receipt=FunctionType(prior.parity_receipt.__code__,dict(prior.parity_receipt.__globals__,write=write),prior.parity_receipt.__name__)
scoped_parity=FunctionType(prior.scoped_parity.__code__,dict(prior.scoped_parity.__globals__,parity_receipt=parity_receipt),prior.scoped_parity.__name__)
# Remove only the original gradient stage, preserving selected-call gate and
# adapter/base equality checks. The removed body is retained for exact inverse.
original_screen_source=prior.routed_screen
start=original_screen_source.index('            policy.zero_grad(set_to_none=True)')
end=original_screen_source.index('        finally:\n            modules.resident._active = previous',start)
removed_gradient=original_screen_source[start:end]
source=original_screen_source[:start]+original_screen_source[end:]
start=source.index('        rows = modules.scheduler.trainable_rows(policy, torch)')
end=source.index("        require(namespace['adapter_checksum']",start)
removed_gradient_checks=source[start:end]
source=source[:start]+source[end:]
old_gradient_fields='actual_paper_loss=scalar, partial_mean_gradient_norm_FP32=float(norm), gradient_reduction=reduction,'
new_gradient_fields='actual_paper_loss=None, partial_mean_gradient_norm_FP32=None, gradient_reduction=None, backward_steps=0,'
require(source.count(old_gradient_fields)==1,'One original partial-gradient receipt field seam')
source=source.replace(old_gradient_fields,new_gradient_fields)
old_teardown="    finally:\n        namespace['dist'].destroy_process_group()"
new_teardown="    finally:\n        runtime_factory.close()\n        namespace['dist'].destroy_process_group()"
require(source.count(old_teardown)==1,'One original default-group teardown')
source=source.replace(old_teardown,new_teardown)
inverse=source.replace(new_gradient_fields,old_gradient_fields)
inverse=inverse.replace(new_teardown,old_teardown)
inverse=inverse.replace("        require(namespace['adapter_checksum']",removed_gradient_checks+"        require(namespace['adapter_checksum']",1)
inverse=inverse.replace('        finally:\n            modules.resident._active = previous',removed_gradient+'        finally:\n            modules.resident._active = previous',1)
require(inverse==original_screen_source,'Complete original screen inverse outside held backward/gradient receipt fields')
screen_globals=dict(prior.screen.__globals__,canonical_first=canonical_first,scoped_parity=scoped_parity,write=write)
exec(compile(ast.parse(source),str(ENTRY)+':Q_only_screen','exec'),screen_globals)
screen=screen_globals['screen']
namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,
    admission=admission,queue_sources=queue_sources,rank_leases=rank_leases,require=require,
    read=read,sha=sha,write=write,load=load,screen=screen)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission,require=require),prior.main.__name__)
if __name__=='__main__':main()
