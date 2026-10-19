"""Fresh first-layer QKV capture then the unchanged bounded forward screen.

Rebuild retired inputs from the original checkpoint and document2. Stop the
native decoder at its attention boundary; no model update or model export.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import FunctionType,MethodType,SimpleNamespace

try:
    from . import large_sft_local_token_layer_probe as parent
    from . import large_sft_checkpoint_scalars as canonical
    from . import large_sft_local_range_online_probe as probe
except ImportError:
    import large_sft_local_token_layer_probe as parent
    import large_sft_checkpoint_scalars as canonical
    import large_sft_local_range_online_probe as probe


def source():
    original=inspect.getsource(parent.run);suffix=original[original.index('    incoming=('):]
    seams=[(suffix,'    return _capture({**globals(),**locals()})\n'),
        ("elif name.endswith('layer_scalar'):","elif source is None and name.endswith('layer_scalar'):"),
        ("value=torch.full(target.shape,.001,dtype=torch.float32)","value=torch.zeros(target.shape,dtype=torch.float32)"),
        ('cap=(28 if card==5 else 23)*2**30','cap=(28 if card==5 else 22)*2**30'),
        ('signal.alarm(300)','signal.alarm(180)'),
        ("TimeoutError('300second native token layer screen')","TimeoutError('180second fresh native QKV capture')")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


def capture(scope):
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch,policy,native,owner,root,output,plan=(scope[k] for k in ('torch','policy','native','owner','root','output','plan'))
    try:from . import large_sft_qkv_reuse as qkv
    except ImportError:import large_sft_qkv_reuse as qkv
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_local_range_fresh_capture_v1',complete=False,layer=0,window=1024,scale=1.,dropout=0.,
        physical_gpu=plan['physical_gpu'],fixture_sha256=parent.base.sha(plan['inputs']),source_sha256=plan['source_sha256'],
        checkpoint_identity=plan['checkpoint_identity'],tensors={},scope=__doc__,updates=0,model_exported=False)
    class Captured(Exception):pass
    module=policy.text_model.layers[0].self_attn;original=module.forward
    def interface(attention,q,k,v,mask,dropout=0.,scaling=1.,**kwargs):
        assert attention is module and mask is None and dropout==0 and scaling==1 and module.sliding_window==1024
        for name,value,heads in (('Q',q,32),('K',k,16),('V',v,16)):
            assert tuple(value.shape)==(1,heads,32212,256) and value.dtype==torch.bfloat16 and bool(torch.isfinite(value).all())
            path=output/(name+'.safetensors');save_file({name:value.detach().cpu().contiguous()},str(path))
            report['tensors'][name]=dict(path=str(path),sha256=parent.base.sha(path),shape=list(value.shape),stride=list(value.stride()),dtype='torch.bfloat16')
        raise Captured()
    function=original.__func__
    replacement=FunctionType(function.__code__,{**function.__globals__,'ALL_ATTENTION_FUNCTIONS':SimpleNamespace(get_interface=lambda *_:interface)},
        function.__name__,function.__defaults__,function.__closure__);replacement.__kwdefaults__=function.__kwdefaults__
    bound=MethodType(replacement,module)
    module.forward=bound
    try:
        with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
            report['checkpoint_layer_scalars']=canonical.verify(torch,policy,reader)
        assert report['checkpoint_layer_scalars']['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
        with scope['norms'].binding(policy,torch,scope['native_norm'],enabled=True),scope['weights'].binding(owner,[0],4*2**30,enabled=True),qkv.binding(policy,native,enabled=True),torch.no_grad():
            try:policy.text_model.layers[0](root,position_embeddings=scope['positions'],shared_kv_states={},attention_mask=None)
            except Captured:pass
        assert set(report['tensors'])=={'Q','K','V'}
        report['complete']=True
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';raise
    finally:
        assert module.forward is bound;module.forward=original
        owner.close();report['methods_restored']=True
        report['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved();report['allocator_cap_bytes']=scope['cap']
        parent.base.write(output/'result.json',report);signal.alarm(0)


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert parent.base.sha(path)==digest,path
    try:from .large_sft_token_pipeline_diagnostics import verify_checkpoint
    except ImportError:from large_sft_token_pipeline_diagnostics import verify_checkpoint
    verify_checkpoint(plan['checkpoint_identity'])
    namespace={**vars(parent),'_capture':capture}
    exec(compile(source(),__file__+':checkpoint_first_native_QKV_capture','exec'),namespace)
    return namespace['run'](plan,output)


def controller(plan,output):
    output.mkdir(parents=True,exist_ok=False);report=dict(complete=False,passed=False,scope=__doc__,source_sha256=plan['source_sha256'])
    signal.alarm(420)
    try:
        capture_path=output/'capture'
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--capture','--plan',plan['plan_path'],'--output',str(capture_path)],timeout=185)
        report['capture_exit_code']=result.returncode;assert result.returncode==0,'Fresh native QKV capture failed; attention screen not started'
        record=parent.base.read(capture_path/'result.json');assert record['complete'] and record['methods_restored']
        from large_sft_capture_oracle_probe import PREDECLARED_POLICY
        fresh=dict(devices=[3,0],worker_seconds=180,GPU_cap_bytes=8*2**30,host_bound_GiB=8,lengths=probe.LENGTHS,
            timing_rotations=7,updates=0,early_two_primary_speedup=.95,policy=PREDECLARED_POLICY,capture=record['tensors'],
            fresh_capture=dict(path=str(capture_path/'result.json'),sha256=parent.base.sha(capture_path/'result.json')),
            source_sha256=plan['source_sha256'])
        screen_plan=output/'fresh_screen.plan.json';parent.base.write(screen_plan,fresh)
        result=subprocess.run([sys.executable,str(Path(probe.__file__).resolve()),'--plan',str(screen_plan),'--output',str(output/'screen')],timeout=210)
        report['screen_exit_code']=result.returncode;assert result.returncode==0
        screened=parent.base.read(output/'screen/result.json');report.update(complete=screened['complete'],passed=screened['passed'])
        report['fresh_screen_plan_sha256']=parent.base.sha(screen_plan)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:signal.alarm(0);parent.base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--capture',action='store_true');parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();(run if args.capture else controller)(parent.base.read(args.plan),args.output)
