"""Isolated source-exact loader seam; only frozen packed matrix loading changes."""
import ast
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2]
ORIGINAL=ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
ORIGINAL_SHA='5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92'
FACTORY25=ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py'
FACTORY25_SHA='a5603beb2902164f07e4fee017b5c2d280a2d0977ce919b54c7dd734ccd294f0'
BEFORE='''                packed = {key: reader.get_tensor(stem + "." + key)
                          for key in ("weight_packed", "weight_scale", "weight_shape")}
                value = PackedQuantizationCompressor.decompress(packed, scheme)["weight"]
                del packed'''
AFTER='''                loaded[name] = _row_first_quantized(reader, stem, target, scheme)
                loaded[name].requires_grad_(target.requires_grad)
                continue'''


def require(ok,message):
    if not ok:raise ValueError(message)


def row_first_quantized(reader,stem,target,scheme):
    import torch
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from torch.distributed.tensor import DTensor,Shard
    require(isinstance(target,DTensor) and target.placements==(Shard(0),) and target.device_mesh.ndim==1
        and target.device_mesh.size()==6 and not target.requires_grad and target.dtype==torch.bfloat16,
        'Exact frozenBF16 originalsix row-sharded target')
    n,k=target.shape;require(n>=2048 and n%64==0 and k%32==0 and target.stride()==(k,1)
        and stem.startswith('model.language_model.layers.'),'Original row-major packed text projection')
    require(scheme.weights.num_bits==4 and scheme.weights.group_size==32 and scheme.weights.symmetric is True
        and scheme.weights.actorder is None and scheme.weights.strategy=='group','Exact original INT4/BF16 group32 decode')
    rank=target.device_mesh.get_local_rank();chunk=(n+5)//6;begin=min(n,rank*chunk);end=min(n,begin+chunk)
    packed={key:reader.get_tensor(stem+'.'+key) for key in ('weight_packed','weight_scale','weight_shape')}
    q,s,shape=packed['weight_packed'],packed['weight_scale'],packed['weight_shape']
    require(q.device.type==s.device.type=='cpu' and q.dtype==torch.int32 and s.dtype==torch.bfloat16
        and tuple(q.shape)==(n,k//8) and tuple(s.shape)==(n,k//32) and shape.tolist()==[n,k]
        and q.is_contiguous() and s.is_contiguous(),'Same original packed rows/scales/shape')
    local_shape=shape.clone();local_shape[0]=end-begin
    local=PackedQuantizationCompressor.decompress({'weight_packed':q[begin:end,:],
        'weight_scale':s[begin:end,:],'weight_shape':local_shape},scheme)['weight'].to(dtype=torch.bfloat16)
    require(tuple(local.shape)==(end-begin,k) and local.is_contiguous(),'Exact original unpadded local rows')
    value=DTensor.from_local(local,target.device_mesh,target.placements,run_check=False,shape=target.shape,stride=target.stride())
    require(value.shape==target.shape and value.stride()==target.stride() and value.placements==target.placements
        and value.device_mesh is target.device_mesh and value.to_local().shape==target.to_local().shape,'Original global/local tensor identity contract')
    return value


def initializer_source(source):
    require(source.count(BEFORE)==1 and AFTER not in source,'Exact original packed loading seam')
    changed=source.replace(BEFORE,AFTER,1)
    require(changed.replace(AFTER,BEFORE,1)==source,'Exact loader inverse; all LoRA/head/norm/buffer/state code unchanged')
    ast.parse(changed);return changed


def setup(original,factory25):
    require(Path(inspect.getsourcefile(original.init_policy)).resolve()==ORIGINAL
        and hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()==ORIGINAL_SHA
        and factory25.init_policy is original.init_policy and Path(factory25.__file__).resolve()==FACTORY25
        and hashlib.sha256(FACTORY25.read_bytes()).hexdigest()==FACTORY25_SHA,'Current exact original factory25 initializer')
    namespace={**original.init_policy.__globals__,'_row_first_quantized':row_first_quantized}
    exec(compile(initializer_source(inspect.getsource(original.init_policy)),__file__+':row_first','exec'),namespace)
    return SimpleNamespace(make_policy=factory25.make_policy,init_policy=namespace['init_policy'],
        bf16_lora_forward=factory25.bf16_lora_forward,production_admission=False)
