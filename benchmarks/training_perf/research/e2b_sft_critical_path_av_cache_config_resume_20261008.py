"""Surgical extension of the original SAC selector: cache represented AV outputs."""
import hashlib
from pathlib import Path


def require(value,message):
    if not value:raise ValueError(message)


def selected_av(op,args,torch):
    if op!=torch.ops.aten.bmm.default or len(args)!=2:return False
    probability,value=args
    if probability.ndim!=3 or value.ndim!=3:return False
    heads,rows,keys=probability.shape
    return (heads==8 and rows==keys and 7168<rows<=8192 and value.shape in ((8,rows,256),(8,rows,512))
        and probability.dtype==value.dtype==torch.bfloat16 and probability.device==value.device
        and probability.stride()==(rows*rows,rows,1) and value.stride()==(0,value.shape[-1],1))


EXTRA_COUNTS="""    av_counts = {\"saved_calls\": 0, \"reused_calls\": 0, \"saved_output_bytes\": 0, \"avoided_matrix_flops\": 0}
    av_records = []
"""
EXTRA_POLICY="""        if selected_av(op, args, torch):
            if ctx.is_recompute:
                raise ValueError(\"Original SAC forward policy called during replay\")
            probability, value = args
            output = ctx.op_output
            if output.shape != (8, probability.shape[1], value.shape[-1]) or output.dtype != torch.bfloat16:
                raise ValueError(\"Represented AV output shape/dtype changed\")
            if len(av_records) >= 245:
                raise ValueError(\"Original seven-pass/35-layer AV call budget exceeded\")
            av_counts[\"saved_calls\"] += 1
            av_counts[\"saved_output_bytes\"] += output.numel() * output.element_size()
            av_records.append({\"ordinal\": len(av_records), \"tokens\": probability.shape[1], \"width\": value.shape[-1],
                \"probability_shape\": list(probability.shape), \"probability_stride\": list(probability.stride()),
                \"value_shape\": list(value.shape), \"value_stride\": list(value.stride()),
                \"output_shape\": list(output.shape), \"output_stride\": list(output.stride()), \"dtype\": str(output.dtype),
                \"output_bytes\": output.numel() * output.element_size(), \"is_recompute\": False})
            return CheckpointPolicy.MUST_SAVE
"""
EXTRA_REPLAY="""            if selected_av(op, args, torch):
                av_counts[\"reused_calls\"] += 1
                av_counts[\"avoided_matrix_flops\"] += 2 * 8 * args[0].shape[1] * args[0].shape[2] * args[1].shape[-1]
"""
EXTRA_METADATA="""    metadata[\"attention_av_cache\"] = {\"counts\": av_counts, \"records\": av_records,
        \"scope\": \"Only original BF16 attention AV bmm outputs; original MLP selectors/counts unchanged\",
        \"output_dtype\": \"torch.bfloat16\", \"cast_or_clone_added\": False}
"""

PATCHES=(
 ('    def selected_mm(op, args):\n',EXTRA_COUNTS+'    def selected_mm(op, args):\n'),
 ('        return CheckpointPolicy.PREFER_RECOMPUTE\n',EXTRA_POLICY+'        return CheckpointPolicy.PREFER_RECOMPUTE\n'),
 ('            return op(*args, **(kwargs or {}))\n',EXTRA_REPLAY+'            return op(*args, **(kwargs or {}))\n'),
 ('    return contexts, metadata\n',EXTRA_METADATA+'    return contexts, metadata\n'))


def fork_source(source):
    for before,after in PATCHES:
        require(source.count(before)==1,'Original SAC cache seam changed')
        source=source.replace(before,after,1)
    return source


def inverse_source(source):
    for before,after in reversed(PATCHES):
        require(source.count(after)==1,'Exact SAC cache inverse seam changed')
        source=source.replace(after,before,1)
    return source


def configure(text,mode,source_path,source_sha256):
    source=Path(source_path).read_text()
    require(hashlib.sha256(source.encode()).hexdigest()==source_sha256,'Frozen original SAC source changed')
    require(mode=='mlp_window_capacity','Only original capacity selector is admitted')
    namespace=dict(selected_av=selected_av)
    exec(compile(fork_source(source),str(source_path)+':attention_AV_cache','exec'),namespace)
    contexts,metadata=namespace['configure'](text,mode)
    require(metadata['device_capacity_bytes']>28*2**30,'AV cache is admitted only on original32GiB capacity route')
    return contexts,metadata
