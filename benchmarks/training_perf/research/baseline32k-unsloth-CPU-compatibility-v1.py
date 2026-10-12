"""Default-off isolated CPU import/ABI screen; no model, dataset or CUDA work."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

OUTPUT=Path('/env/receipts/CPU-compatibility-v1.json')
MODULES=('torch','tokenizers','safetensors.torch','transformers','accelerate','datasets','peft','trl','triton','bitsandbytes','xformers.ops')
LIMITS=dict(wall_seconds=60,worker_alarm_seconds=40,RSS_bytes=2**30,
    address_space_policy='No1GiB RLIMIT_AS: shared Torch/CUDA library virtual mappings can exceedRSS. ActualRSS watchdog1GiB and root20ms/60s controller bound.',
    CPU=44,output_bytes=2**20)

def atomic(value):
    raw=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if len(raw.encode())>LIMITS['output_bytes']:raise ValueError('Bounded compact receipt')
    temporary=OUTPUT.with_suffix('.tmp');temporary.write_text(raw);os.replace(temporary,OUTPUT)

def screen():
    if (os.environ.get('BASELINE32K_UNSLOTH_CPU_CHECK_ROOT_ALLOWED')!='1'
        or os.sched_getaffinity(0)!={44} or os.environ.get('CUDA_VISIBLE_DEVICES')!=''
        or Path(sys.prefix)!=Path('/env/venv') or list(Path('/dev').glob('nvidia*'))
        or any(os.environ.get(name)!='1' for name in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'))):
        raise ValueError('Root-owned existing isolated CPU44 venv; no CUDA devices and HuggingFace offline')
    if OUTPUT.exists():raise ValueError('Append-only owned receipt already exists')
    began=time.monotonic();closed=threading.Event()
    result=dict(default_off=False,passed=False,closed=False,source_scope='CPU import/CPU tensor ABI only',
        limits=LIMITS,CPU=44,PID=os.getpid(),modules=[],current_module=None,
        explicit_CUDA_kernel_calls=0,CUDA_device_exposure=0,library_internal_driver_queries=None,
        model_dataset_downloads=0,packages_installed=0,peak_observed_RSS_bytes=0,
        Unsloth_GPU_loader_qualified=False,CUDA_kernel_ABI_qualified=False,training_quality_qualified=False)
    # Only the main thread publishes. Raising unwinds any interrupted import
    # or temporary write before the final atomic receipt, avoiding two writers.
    def alarm(*_):raise TimeoutError('Bounded40s CPU import deadline')
    signal.signal(signal.SIGALRM,alarm);signal.alarm(40)
    def interrupted(signum,*_):raise InterruptedError('CPU import signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def monitor():
        while not closed.wait(.02):
            lines=Path('/proc/self/status').read_text().splitlines()
            rss=next(int(line.split()[1])*1024 for line in lines if line.startswith('VmRSS:'))
            result['peak_observed_RSS_bytes']=max(result.get('peak_observed_RSS_bytes',0),rss)
            if rss>LIMITS['RSS_bytes']:
                # Preserve the last pre-import phase receipt. Root must retain
                # exit70 as a budget failure, not manufacture a closed pass.
                os.write(2,b'CPU importRSS exceeded1GiB; last phase receipt retained\n');os._exit(70)
    thread=threading.Thread(target=monitor,daemon=True)
    try:
        thread.start();atomic(result)
        for name in MODULES:
            result['current_module']=name;atomic(result);start=time.monotonic()
            try:
                module=importlib.import_module(name)
                item=dict(name=name,imported=True,seconds=time.monotonic()-start,file=getattr(module,'__file__',None))
                if name=='torch':
                    module.set_num_threads(1);module.set_num_interop_threads(1)
                    if module.cuda.is_initialized():raise ValueError('CUDA context unexpectedly initialized')
                    x=module.arange(16,dtype=module.float32,device='cpu').reshape(4,4).requires_grad_(True)
                    loss=(x@module.ones((4,4),device='cpu')).sum();loss.backward()
                    if not bool(module.isfinite(x.grad).all()) or x.grad.device.type!='cpu':raise ValueError('CPU-only tensor/VJP failed')
                    item.update(version=str(module.__version__),compiled_CUDA_version=module.version.cuda,CPU_tensor_VJP_passed=True,CUDA_initialized=False)
                if name=='transformers':
                    getattr(module,'Gemma4Config');getattr(module,'Gemma4ForConditionalGeneration')
                    item['Gemma4_classes_available']=True
            except (TimeoutError,InterruptedError):raise
            except Exception as error:
                item=dict(name=name,imported=False,seconds=time.monotonic()-start,error=type(error).__name__+': '+str(error)[:4096])
            result['modules'].append(item);atomic(result)
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():raise ValueError('CPU screen triggered CUDA initialization')
        result.update(passed=all(row['imported'] for row in result['modules']),current_module=None,
            inventory={d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions()},
            unsloth_import='Deferred: FastModel import/loading needs a GPU-specific check under an actual lease; metadata install does not qualify it.',
            no_pretrained_load_or_dataset_access=True)
    except BaseException as error:result['error']=type(error).__name__+': '+str(error)[:4096]
    finally:
        closed.set()
        if thread.is_alive():thread.join(timeout=1)
        signal.alarm(0)
        result.update(closed=True,seconds=time.monotonic()-began);atomic(result)
    print(json.dumps(dict(passed=result['passed'],receipt=str(OUTPUT),seconds=result['seconds'])))
    return 0 if result['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(screen())
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"Docker_calls":0}')
