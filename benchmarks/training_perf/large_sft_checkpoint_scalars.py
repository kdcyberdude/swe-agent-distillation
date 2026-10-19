"""Restore the native checkpoint-first initialization of frozen layer scales.

The prototype's unconditional fallback replaced60 pretrained values with ones.
Keep original seed/LoRA/materialization logic; use ones only without a mapping,
as both original native initializers do. Verify every loaded checkpoint scale.
"""
import builtins
import hashlib
import inspect

try:
    from . import large_sft_token_pipeline_run as parent
except ImportError:
    import large_sft_token_pipeline_run as parent


def corrected_source(source):
    return parent.layers.stage.fast.local.attention.replace(source,[
        ("elif name.endswith('layer_scalar'):value=torch.ones(target.shape,dtype=torch.bfloat16)",
         "elif source is None and name.endswith('layer_scalar'):value=torch.ones(target.shape,dtype=torch.bfloat16)",1),
    ])


_scope=dict(vars(parent))
exec(builtins.compile(corrected_source(inspect.getsource(parent.materialize)),__file__+':native_checkpoint_first','exec'),_scope)
_materialize=_scope['materialize']


def verify(torch,policy,reader):
    assert len(policy.text_model.layers)==60
    digest=hashlib.sha256();values=[]
    for index,layer in enumerate(policy.text_model.layers):
        expected=reader.get_tensor(f'model.language_model.layers.{index}.layer_scalar').to(dtype=torch.bfloat16)
        actual=layer.layer_scalar.detach().to(device='cpu',dtype=torch.bfloat16)
        assert actual.numel()==expected.numel()==1
        assert torch.equal(actual.view(torch.int16),expected.view(torch.int16)),('Checkpoint layer scale differs',index)
        digest.update(actual.contiguous().view(torch.uint8).numpy().tobytes());values.append(float(actual.reshape(-1)[0]))
    return dict(layers=60,all_checkpoint_scalar_bytes=True,sha256=digest.hexdigest(),values=values)


def materialize(torch,policy,native,old,rank,stage_index):
    from safetensors import safe_open
    _materialize(torch,policy,native,old,rank,stage_index)
    with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
        return verify(torch,policy,reader)


def probe_compile(source,filename,mode):
    source=corrected_source(source)
    source=parent.layers.stage.fast.local.attention.replace(source,[
        ("        root=reader.get_tensor('model.language_model.embed_tokens.weight')",
         "        _scalar_proof=_verify_checkpoint_scalars(torch,policy,reader)\n"
         "        root=reader.get_tensor('model.language_model.embed_tokens.weight')",1),
        ('    def publish():\n',"    report['checkpoint_layer_scalars']=_scalar_proof\n"
         "    assert _scalar_proof['sha256']==plan['expected_checkpoint_layer_scalar_sha256']\n    def publish():\n",1),
    ])
    return builtins.compile(source,filename,mode)
