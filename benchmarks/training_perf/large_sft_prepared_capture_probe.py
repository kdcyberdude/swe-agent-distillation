"""CUDA correlation canary through the shared native Marlin apply boundary."""
import inspect
from types import SimpleNamespace

try:
    from . import large_sft_bounded_capture_probe as parent
    from . import large_sft_prepared_transport_capture as capture
except ImportError:
    import large_sft_bounded_capture_probe as parent
    import large_sft_prepared_transport_capture as capture

validate_plan=parent.validate_plan

SEAMS=[
    ("        return ops.marlin_gemm(inputs,None,packed,None,permuted,None,None,None,workspace,\n"
     "            scalar_types.uint4b8,1024,n,k,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)",
     "        return marlin.apply_gptq_marlin_linear(inputs,packed,permuted,marlin.marlin_make_empty(inputs.device),\n"
     "            workspace,scalar_types.uint4b8,output_size_per_partition=n,input_size_per_partition=k,\n"
     "            use_fp32_reduce=True,input_dtype=torch.bfloat16)"),
    ("capture=bounded.Capture(dict(torch=torch,native=native,rank=3,output=args.output))",
     "capture=bounded.Capture(dict(torch=torch,native=native,rank=3,output=args.output,marlin=marlin,\n"
     "        prepared_projection_groups={(id(packed),id(permuted)):spec}))"),
    ("    def check():\n        actual=native._native_forward(x,spec)",
     "    saved_forward=native._native_forward\n"
     "    def check():\n        actual=saved_forward(x,spec)"),
    ("    assert native._native_forward is operation and proof['bytes']<8*2**20",
     "    assert native._native_forward is operation and proof['bytes']<8*2**20\n"
     "    assert proof['actual_apply_hook_restored'] and proof['native_forward_unmodified']"),
]


def source():
    original=inspect.getsource(parent.main);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**vars(parent),'bounded':SimpleNamespace(Capture=capture.Capture),'__doc__':__doc__}
exec(compile(source(),__file__+':shared_native_apply_boundary','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
