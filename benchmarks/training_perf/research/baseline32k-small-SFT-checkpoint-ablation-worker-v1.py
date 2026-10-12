"""Original32K warmup/reset; measured early-stop disabled, stop before clip/Adam."""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

prior=__import__('baseline32k-small-SFT-native-window-pilot-worker-v1')
provenance=__import__('baseline32k-small-SFT-checkpoint-ablation-observer-v1')
HERE,ROOT,old,observer=prior.HERE,prior.ROOT,prior.old,prior.observer
require,read,write,sha,load=prior.require,prior.read,prior.write,prior.sha,prior.load
PREFIX='baseline32k-small-SFT-checkpoint-ablation-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
OPERATION=dict(prior.OPERATION,checkpoint_early_stop_measured=False,measured_Adam_steps=0,
    capture_rank=None,capture_layer=None,capture_repetition=None)
scope=dict(vars(prior.guard),ENTRY=ENTRY,PREP=PREP,AP=AP)
for name,value in vars(prior.guard).items():
    if isinstance(value,FunctionType) and value.__globals__.get('ENTRY')==prior.ENTRY:
        fn=FunctionType(value.__code__,scope,name,value.__defaults__,value.__closure__)
        fn.__kwdefaults__=value.__kwdefaults__;scope[name]=fn
guard=SimpleNamespace(**scope)
def validate_plan(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False
        and plan['dispatch_allowed'] is True and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed'))
        and plan['operation']==OPERATION and plan['root_admission']['admitted'] is True,'Exact root-only ablation plan')
    require(all(plan['cost'][key]==value for key,value in dict(worker_seconds=100,controller_seconds=110,
        queue_seconds=120,cpu_threads=26,host_max_ram_gib=128,owned_output_max_bytes=128*2**20,
        capture_max_bytes=2*2**20,disk_headroom_bytes=8*2**30).items()),'Exact approved ablation resources')
    return plan
def admission(path):
    require(Path(path).resolve()==AP,'Exact checkpoint ablation admission')
    prep,plan=read(PREP),read(path);validate_plan(prep,plan)
    guard.review_sources(plan)
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Changed ablation source:'+path)
    return plan
def queue_sources(plan):return guard.queue_sources(plan)

class Window(prior.binding.Pilot):
    def capture(self,*args):return None

def bind_native(native,pilot,trace):
    edits=[('    initial_adapter_sha256 = adapter_digest()\n',
        '    initial_adapter_sha256 = adapter_digest()\n    _window.initial(initial_adapter_sha256)\n    _sft600.install(text)\n',1),
        ('    for repetition in range(args.repeats + 1):\n',
         '    for repetition in range(args.repeats + 1):\n        _sft600.begin(repetition)\n',1),
        ('                    states = hidden(ids)\n','                    with _sft600.forward_context():\n                        states = hidden(ids)\n',1),
        ('        with torch.no_grad():\n            for p in parameters:\n                p.grad.mul_(min(1., 1. / norm))\n',
         '        _sft600.preclip(parameters,parameter_names,saved_gradients,gradients.hexdigest(),norm,losses,world,rows,initial_adapter_sha256)\n        with torch.no_grad():\n            for p in parameters:\n                p.grad.mul_(min(1., 1. / norm))\n',1)]
    native.main=observer.private(native.main,trace,edits,globals_override=dict(_window=pilot))

EDITS=[("signal.alarm(180)","signal.alarm(100)",1),
    ("native=load(source,'frozen_native32K_SFT')",
     "native=load(source,'frozen_native32K_SFT')\n    pilot=Window(torch,plan,output,rank)\n    trace=provenance.Observer(torch,plan,output,rank,prior)\n    bind_native(native,pilot,trace)",1),
    ("'--repeats','1','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none','--profile','--profile-rank','2','--profile-repetition','1']",
     "'--repeats','1','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none']",1),
    ('with chunks.binding(torch, gemma, enabled=True):','with chunks.binding(torch, gemma, enabled=True), pilot.binding(gemma):',1),
    ('            native.main()\n',
     '            try:\n                native.main()\n            except provenance.StoppedBeforeMeasuredAdam:\n                require(trace.repetition==1,"Actual original measured preclip frontier")\n            finally:\n                trace.close()\n            torch.distributed.destroy_process_group()\n',1),
    ("    if rank == 2:\n        require((output/'rank2.trace.json').stat().st_size <= 256*2**20, 'Bounded256MiB retainedtrace')\n",
     '    # Checkpoint provenance replaces the original profiler artifact.\n',1)]
run=observer.private(old.run,None,EDITS,globals_override=dict(guard=guard,provenance=provenance,
    prior=prior,Window=Window,bind_native=bind_native))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.run:run(admission(args.plan),args.output)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
