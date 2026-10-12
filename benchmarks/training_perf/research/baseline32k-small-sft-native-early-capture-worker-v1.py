"""Default-off original native one-sweep capture; stop all ranks before clip/Adam."""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

old=__import__('grpo-fullcycle-root-default-20261011-baseline32k-small-sft-worker-profile-v6')
observer=__import__('baseline32k-SFT600-observer-v1')
binding=__import__('baseline32k-small-sft-native-early-capture-binding-v1')
HERE,ROOT=old.HERE,old.ROOT
PREFIX='baseline32k-small-sft-native-early-capture-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
require,sha,read,write,load=old.require,old.sha,old.read,old.write,old.load
OPERATION=dict(recipe='small_sft',context_cap=32768,actual_tokens=[32140,32101,32212,32142,32078,32157],
    attention='original_sdpa',activation_storage='gpu',checkpoint_cache='none',trajectory=True,repeats=0,
    allocator='expandable_segments:True',mlp_chunk_tokens=1024,deterministic=False,
    capture_rank=2,capture_layer=1,anchor_layer=33,capture_repetition=0,clip_calls=0,Adam_calls=0,reset_copies=0)
scope=dict(vars(old.guard),ENTRY=ENTRY,PREP=PREP,AP=AP)
for name,value in vars(old.guard).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(old.guard):
        function=FunctionType(value.__code__,scope,name,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;scope[name]=function
guard=SimpleNamespace(**scope)

def validate_plan(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact protected native capture packet')
    require(plan['operation']==OPERATION and plan['root_admission']['admitted'] is True,'Root-only native capture')
    expected=dict(worker_seconds=100,controller_seconds=110,queue_seconds=120,cpu_threads=26,host_max_ram_gib=128,
        fixture_max_bytes=512*2**20,mask_max_bytes=2**20,anchors_max_bytes=256*2**10,
        owned_output_max_bytes=544*2**20,disk_headroom_bytes=8*2**30)
    require(all(plan['cost'][key]==value for key,value in expected.items()),'Exact bounded capture resources')
    return plan

def admission(path):
    require(Path(path).resolve()==AP,'Exact fresh root admission path')
    plan=validate_plan(read(PREP),read(path));guard.review_sources(plan)
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Changed capture source:'+name)
    return plan

def queue_sources(plan):return guard.queue_sources(plan)

NATIVE_EDITS=[('    initial_adapter_sha256 = adapter_digest()\n',
    '    initial_adapter_sha256 = adapter_digest()\n    _sft600.initial(initial_adapter_sha256)\n',1),
    ('        batch_index = schedule.index(repetition)\n',
     '        _sft600.begin(repetition,examples)\n        batch_index = schedule.index(repetition)\n',1),
    ('        if reset:\n            with torch.no_grad():\n                for p, initial in zip(parameters, original):\n                    p.copy_(initial)\n            optimizer = torch.optim.AdamW(parameters, lr=1e-5)\n',
     '        optimizer = torch.optim.AdamW(parameters, lr=1e-5)  # Fresh initial sweep; no reset copies.\n',1),
    ('        with torch.no_grad():\n            for p in parameters:\n                p.grad.mul_(min(1., 1. / norm))\n',
     '        _sft600.finish(parameters,parameter_names,gradients.hexdigest(),norm,losses,world,initial_adapter_sha256,adapter_digest())\n        with torch.no_grad():\n            for p in parameters:\n                p.grad.mul_(min(1., 1. / norm))\n',1)]

def bind_native(native,capture):
    native.main=observer.private(native.main,capture,NATIVE_EDITS)

EDITS=[("TimeoutError('180s baseline fit bound')));signal.alarm(180)",
    "TimeoutError('100s native capture bound')));signal.alarm(100)",1),
    ("native=load(source,'frozen_native32K_SFT')",
     "native=load(source,'frozen_native32K_SFT')\n    capture=binding.Capture(torch,plan,output,rank,guard)\n    bind_native(native,capture)",1),
    ("'--repeats','1','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none','--profile','--profile-rank','2','--profile-repetition','1']",
     "'--repeats','0','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none']",1),
    ('with chunks.binding(torch, gemma, enabled=True):',
     'from transformers import masking_utils\n        with chunks.binding(torch, gemma, enabled=True), capture.binding(gemma,masking_utils):',1),
    ('            native.main()\n',
     '            try:\n                native.main()\n            except binding.CompletedBeforeClip:\n                require(capture.frontier is not None,"Joined all-rank native preclip stop")\n            else:\n                raise RuntimeError("Native capture must stop before clip/Adam")\n        torch.distributed.destroy_process_group()\n        capture.publish(cleanup=True)\n',1),
    ("    if rank == 2:\n        require((output/'rank2.trace.json').stat().st_size <= 256*2**20, 'Bounded256MiB retainedtrace')\n",'    # No profiler or training-state export in this native diagnostic.\n',1)]
run=observer.private(old.run,None,EDITS,globals_override=dict(guard=guard,binding=binding,bind_native=bind_native))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.run:run(admission(args.plan),args.output)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"authority_calls":0}')
