"""Existing qualified MLP-scratch profile with device-safe autograd NVTX shapes."""
from pathlib import Path

source = Path(__file__).with_name('small_sft_compressed_mlp_scratch_profile.py').read_text()
edits = [
    ('import small_sft_compressed_mlp_scratch_model_run as parent',
     'import small_sft_compressed_mlp_scratch_model_run as parent\nimport small_sft_operator_shapes as shapes'),
    ('    source = parent.rewrite(source)','    source = shapes.rewrite_worker(parent.rewrite(source))'),
    ('    scopes = CallScopes(SimpleNamespace(profiler=SimpleNamespace(record_function=torch.cuda.nvtx.range)))',
     "    observer = shapes.Observer(torch,rank=int(os.environ.get('LOCAL_RANK','0')),output=output)\n    scopes = CallScopes(SimpleNamespace(profiler=SimpleNamespace(record_function=torch.cuda.nvtx.range)))"),
    ('_call_scopes=scopes)','_call_scopes=scopes, _sft_shapes_observer=observer)'),
    ('        scopes.restore()','        scopes.restore()\n        observer.close()'),
    ('No Torch profiler, extra timing events, copies or fences.',
     'Autograd NVTX input shapes; observer synchronizes only before NCCL and after the worker. Diagnostic timing only.'),
]
original = source
for before,after in edits:
    assert source.count(before)==1,before
    source = source.replace(before,after,1)
inverse = source
for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
assert inverse==original
exec(compile(source,__file__+':profile','exec'))
