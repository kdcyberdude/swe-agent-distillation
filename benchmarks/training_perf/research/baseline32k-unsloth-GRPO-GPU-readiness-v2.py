"""Default-off leased GPU2 import/ABI check; no model or dataset loading."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import time

UUID='GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
OUTPUT=Path('/env/receipts/GRPO-GPU-readiness-v2.json')

def run():
    assert os.environ.get('BASELINE32K_UNSLOTH_GPU_READINESS_ROOT_ALLOWED')=='1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('0',UUID) and os.environ.get('NVIDIA_VISIBLE_DEVICES')==UUID
    assert os.sched_getaffinity(0)=={44} and Path(sys.prefix)==Path('/env/venv')
    assert all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'))
    assert not OUTPUT.exists() and Path.cwd()==Path('/env/receipts/GRPO-GPU-readiness-v2-work')
    assert os.environ.get('UNSLOTH_ALLOW_CPU')!='1'
    package=Path('/env/venv/lib/python3.12/site-packages/trl/import_utils.py')
    assert hashlib.sha256(package.read_bytes()).hexdigest()=='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3'
    began=time.monotonic();result=dict(passed=False,closed=False,stage='imports',PID=os.getpid(),expected_UUID=UUID,
        model_or_dataset_loads=0,packages_installed=0,GRPO_complete_cycle_qualified=False,genuine_GRPO_updates=0,
        nominal_scope='Official notebook FastVisionModel import plus tiny CUDA/BF16/AdamW8bit ABI only.')
    def publish():
        raw=json.dumps(result,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<=2**20
        temp=OUTPUT.with_suffix('.tmp');temp.write_text(raw);os.replace(temp,OUTPUT)
    def stop(signum,*_):raise TimeoutError('GPU readiness bounded deadline/signal '+str(signum))
    signal.signal(signal.SIGALRM,stop);signal.alarm(50)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        publish()
        # Official notebook imports Unsloth first, so its process-local trainer
        # patches precede Transformers/TRL. No pretrained model is constructed.
        from unsloth import FastVisionModel,create_locked_down_function
        from trl import GRPOConfig,GRPOTrainer
        import torch
        import bitsandbytes as bnb
        assert torch.cuda.device_count()==1
        props=torch.cuda.get_device_properties(0)
        actual=str(props.uuid);assert actual.removeprefix('GPU-').lower()==UUID.removeprefix('GPU-').lower()
        torch.set_num_threads(1)
        result.update(stage='CUDA_BF16',actual_UUID=actual,device_name=props.name,SM=[props.major,props.minor],
            torch_version=str(torch.__version__),compiled_CUDA_version=torch.version.cuda,
            official_FastVisionModel_imported=True,locked_down_function_available=callable(create_locked_down_function),
            GRPOTrainer_imported=True,FastVisionModel_loader_not_called=True,
            TRL_import_utils_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),UNSLOTH_ALLOW_CPU=False,
            actual_GRPOTrainer_class=GRPOTrainer.__module__+'.'+GRPOTrainer.__qualname__)
        publish()
        x=torch.arange(64*64,device='cuda',dtype=torch.float32).reshape(64,64).mul(1/4096).to(torch.bfloat16).requires_grad_(True)
        loss=(x@torch.eye(64,device='cuda',dtype=torch.bfloat16)).float().square().mean();loss.backward()
        assert bool(torch.isfinite(loss)) and bool(torch.isfinite(x.grad).all()) and bool((x.grad!=0).any())
        parameter=torch.nn.Parameter(torch.zeros(128,128,device='cuda',dtype=torch.bfloat16))
        optimizer=bnb.optim.AdamW8bit([parameter],lr=5e-5,weight_decay=.001)
        before=parameter.detach().clone();((parameter.float()-1).square().mean()).backward()
        assert bool(torch.isfinite(parameter.grad).all()) and bool((parameter.grad!=0).any())
        optimizer.step();torch.cuda.synchronize()
        assert bool(torch.isfinite(parameter).all()) and bool((parameter.detach()!=before).any())
        config=GRPOConfig(output_dir=str(Path.cwd()/'trainer'),per_device_train_batch_size=1,
            gradient_accumulation_steps=2,num_generations=2,max_steps=1,optim='adamw_8bit',loss_type='bnpo',report_to='none')
        assert config.use_vllm is False
        try:importlib.metadata.version('vllm');vllm=True
        except importlib.metadata.PackageNotFoundError:vllm=False
        assert not vllm
        result.update(stage='complete',passed=True,CUDA_BF16_forward_backward_finite_nonzero=True,
            tiny_AdamW8bit_parameter_delta_nonzero=True,optimizer_state={k:dict(dtype=str(v.dtype),device=str(v.device),shape=list(v.shape)) for k,v in optimizer.state[parameter].items() if isinstance(v,torch.Tensor)},
            use_vllm=config.use_vllm,vllm_distribution_present=vllm,
            max_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_Torch_reserved_bytes=torch.cuda.max_memory_reserved(),
            VRAM_scope='Torch allocator only; context/other allocations must be bounded by original host owner guard.',
            unsloth_version=importlib.metadata.version('unsloth'),trl_version=importlib.metadata.version('trl'))
        assert result['max_Torch_reserved_bytes']<=2*2**30
    except BaseException as error:result.update(passed=False,error=type(error).__name__+': '+str(error)[:4096])
    finally:
        signal.alarm(0);result.update(closed=True,seconds=time.monotonic()-began);publish()
    print(json.dumps(dict(passed=result['passed'],receipt=str(OUTPUT),seconds=result['seconds'])))
    return 0 if result['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(run())
    print('{"default_off":true,"framework_Docker_GPU_calls":0,"model_dataset_loads":0}')
