"""Original packed-QAT MPK input ABI; no dense serving fallback."""
from dataclasses import dataclass,asdict

TASK_NAME='gemma31b_original_qat_group32_v1'
ABI='gemma31b.original-qat-group32/v1'


class MissingOriginalQATTask(NotImplementedError):
    pass


@dataclass(frozen=True)
class Buffer:
    name: str
    dtype: str
    shape: tuple[int,...]
    layout: str


def descriptor(m,n,k,*,target_cc,storage_layout='compressed_tensors_N_Kdiv8',bias=False):
    if target_cc not in (89,120):raise ValueError('This milestone targets SM89 and SM120 independently')
    if any(type(v) is not int or v <= 0 for v in (m,n,k)) or k%32 or n%64:
        raise ValueError('Require full represented BF16 inputs, exact group32 K and declared tile-aligned N')
    if storage_layout!='compressed_tensors_N_Kdiv8' or bias:
        raise ValueError('Original checkpoint-layout symmetric no-bias task only; never reinterpret Marlin layout')
    inputs=[Buffer('activation','BF16',(m,k),'row_major'),
            Buffer('weight_packed','I32',(n,k//8),storage_layout),
            Buffer('weight_scale','BF16',(n,k//32),'checkpoint_N_G')]
    outputs=[Buffer('output','BF16',(m,n),'row_major')]
    return dict(ABI=ABI,task_name=TASK_NAME,device_task_type_reserved=126,device_task_type_registered=False,target_cc=target_cc,
        inputs=[asdict(v) for v in inputs],outputs=[asdict(v) for v in outputs],
        params=dict(M=m,N=n,K=k,group_size=32,pack_factor=8,unsigned_offset=8,symmetric=True),
        arithmetic=dict(activation_conversion=False,weight_requantization=False,scale_conversion=False,
            exact_native_Marlin_equivalence='Unproven; native BF16 dequantization/cast staging, FP32 reductions and output must be matched and audited before integration',
            reference='Same original represented BF16 input and original signed-int4/BF16-scales FP64 oracle, with separate BF16-rounded-weight diagnostic'),
        implementation_status='No registered MPK persistent task yet; CPU representation/descriptor only',
        numerical_limits=dict(relative_l2=.01,max_error_over_reference_rms=.1),
        quality='Unchanged full1501 native-correct union, natural greedy42 caps512/1024/128, original32K/24576compaction')


def require_registered_task(registry_names):
    if TASK_NAME not in registry_names:
        raise MissingOriginalQATTask('Missing '+TASK_NAME+': original I32 packedK/group32/BF16-scale task; generic dense BF16 linear is not this ABI')


def emit_registration(graph,activation,packed,scales,output,*,m,n,k,target_cc,registry_names):
    """Concrete narrow registration boundary; fail before an unsupported graph."""
    task=descriptor(m,n,k,target_cc=target_cc)
    require_registered_task(registry_names)
    return graph.register_model_task(task,[activation,packed,scales],[output])
