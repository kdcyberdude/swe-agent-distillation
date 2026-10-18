"""Check cache-relevant decoder epilogue replay on both GPU architectures.

Actual checkpoint norms/scalars and installed decoder forward; represented
root/O/down operation proxies replace attention and MLP. No cache, attention,
projection, backward, model update, memory-fit or useful-SFT claim follows.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
from types import SimpleNamespace
import time

try:
    from .large_sft_root_replay import replay
    from .large_sft_marlin_resource_prepare import identity
except ImportError:
    from large_sft_root_replay import replay
    from large_sft_marlin_resource_prepare import identity


def validate_plan(plan):
    assert plan['physical_gpus']==[0,3] and len(plan['GPU_UUIDs'])==6
    assert plan['layers']==list(range(60)) and plan['tokens']==[1,397,1024]
    assert plan['patterns']==['zero','normal','mixed_scale'] and plan['worker_seconds']==180
    assert plan['updates']==0 and plan['host_GiB']==8 and plan['GPU_GiB']==1
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
    assert identity(plan['checkpoint_identity'])['stat']==plan['checkpoint_identity']['stat']
    import torch
    from safetensors import safe_open
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm,Gemma4TextDecoderLayer
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    config=json.loads(Path(plan['config']).read_text())['text_config']
    assert not config['enable_moe_block'] and config['hidden_size_per_layer_input']==0 and config['hidden_size']==5376
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s root epilogue identity')));signal.alarm(180)
    began=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,passed=False,source_sha256=plan['source_sha256'],scope=__doc__,records=[],fixtures=[],
        all60_checkpoint_scalars_preserved=True,actual_SFT_FLOPs_credited=0,cache_implemented=False,model_integration_admitted=False)
    def publish():
        report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        fixtures=[]
        for tokens in plan['tokens']:
            for index,pattern in enumerate(plan['patterns']):
                values=[];generator=torch.Generator().manual_seed(730+tokens+index)
                for _ in range(3):
                    value=torch.randn((1,tokens,5376),dtype=torch.bfloat16,generator=generator)
                    if pattern=='zero':value.zero_()
                    elif pattern=='mixed_scale':value[:,:,:2688]*=2**-8;value[:,:,2688:]*=2**8
                    values.append(value)
                fixtures.append((tokens,pattern,values))
                report['fixtures'].append(dict(tokens=tokens,pattern=pattern,sha256=[hashlib.sha256(v.view(torch.uint8).numpy().tobytes()).hexdigest() for v in values]))
        with safe_open(plan['checkpoint_identity']['path'],framework='pt',device='cpu') as reader:
            for card in plan['physical_gpus']:
                torch.cuda.set_device(card);props=torch.cuda.get_device_properties(card)
                assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][card].lower().removeprefix('gpu-')
                torch.cuda.set_per_process_memory_fraction(2**30/props.total_memory,card)
                gpu_fixtures=[(n,p,[v.cuda(card) for v in values]) for n,p,values in fixtures]
                for layer_index in plan['layers']:
                    prefix=f'model.language_model.layers.{layer_index}.'
                    norms=[]
                    for name in ('post_attention_layernorm','post_feedforward_layernorm'):
                        norm=Gemma4RMSNorm(5376,eps=config['rms_norm_eps']).to(device=card,dtype=torch.bfloat16)
                        weight=reader.get_tensor(prefix+name+'.weight')
                        assert weight.dtype==torch.bfloat16 and weight.numel()==5376
                        norm.load_state_dict(dict(weight=weight),strict=True);norm.requires_grad_(False);norms.append(norm)
                    scalar=reader.get_tensor(prefix+'layer_scalar');assert scalar.numel()==1 and scalar.dtype==torch.bfloat16
                    module=SimpleNamespace(enable_moe_block=False,hidden_size_per_layer_input=0,
                        input_layernorm=lambda x:x,pre_feedforward_layernorm=lambda x:x,
                        post_attention_layernorm=norms[0],post_feedforward_layernorm=norms[1],layer_scalar=scalar.cuda(card))
                    for tokens,pattern,(root,O,down) in gpu_fixtures:
                        # Stub only the upstream work whose outputs are already
                        # cached; the installed decoder owns its exact epilogue.
                        module.self_attn=lambda **kwargs:(O,None);module.mlp=lambda x:down
                        with torch.no_grad():
                            expected=Gemma4TextDecoderLayer.forward(module,root)
                            actual=replay(torch,module,root,O,down)
                        assert bool(torch.isfinite(actual).all()) and torch.equal(actual.view(torch.int16),expected.view(torch.int16))
                        report['records'].append(dict(physical_gpu=card,layer=layer_index,tokens=tokens,pattern=pattern,
                            layer_scalar=float(scalar),all_output_words_exact=True))
                        del expected,actual
                    del module,norms,norm,weight,scalar
                    if layer_index%10==9:publish()
                torch.cuda.synchronize(card)
                report.setdefault('GPU_peak_reserved_bytes',{})[str(card)]=torch.cuda.max_memory_reserved(card)
                assert torch.cuda.max_memory_reserved(card)<=2**30
                del gpu_fixtures,root,O,down
                torch.cuda.empty_cache()
        assert len(report['records'])==1080
        report.update(complete=True,passed=True,all1080_operation_proxy_output_word_checks_exact=True)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);publish()


if __name__=='__main__':main()
