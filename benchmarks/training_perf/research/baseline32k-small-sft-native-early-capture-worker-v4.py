"""Frozen v3 native capture with fresh AP/routes and a pinned NVMe queue."""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace
prior=__import__('baseline32k-small-sft-native-early-capture-worker-v3')
binding=__import__('baseline32k-small-sft-native-early-capture-binding-v4')
HERE,ROOT,PREFIX=prior.HERE,prior.ROOT,prior.PREFIX
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v4.json');AP=HERE/(PREFIX+'admitted-v4.json')
OUTPUT_BASE=Path('/alex/gemma-swe-training-perf')
OUTPUT_QUEUE=OUTPUT_BASE/'native-early-capture-v4-queue'
PREDECESSOR_SHA256='de7c8d13e95e812148af19533391fe1d6a206d3ed5b8510f23d900e1c347f799'
QUEUE_SOURCE=ROOT/'benchmarks/training_perf/gpu_queue.py'
QUEUE_PREDECESSOR_SHA256='f5d6904ef14ab0d935f4ebe6e3674ab5caea5e24f993284a5d4eeace9e77dc06'
QUEUE_SOURCE_SHA256='1221125e0ed6aa115c6559247b57cd067789fe3325f33dd1ba642d052263c33b'
QUEUE_PREDECESSOR_SOURCE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_quality_pointer_v1_r6/sources'/QUEUE_PREDECESSOR_SHA256
old,observer=prior.old,prior.observer
require,sha,read,write,load=prior.require,prior.sha,prior.read,prior.write,prior.load
OPERATION,NATIVE_EDITS,EDITS=prior.OPERATION,prior.NATIVE_EDITS,prior.EDITS
bind_native=prior.bind_native
original=prior.guard.rank_leases.__globals__
scope=dict(original,ENTRY=ENTRY,PREP=PREP,AP=AP)
for name,value in original.items():
    if isinstance(value,FunctionType) and value.__globals__ is original:
        function=FunctionType(value.__code__,scope,name,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;scope[name]=function
guard=SimpleNamespace(**scope)

def validate_plan(prep,plan):
    predecessor=HERE/(PREFIX+'PREP-v3.json')
    require(sha(predecessor)==PREDECESSOR_SHA256,'Frozen v3 packet unchanged')
    retained=read(predecessor)
    changed={'schema','job_label','source_sha256'}
    require(set(prep)==set(retained)|{'output_routing','queue_source_rebind'} and
        all(prep[k]==v for k,v in retained.items() if k not in changed),
        'Only fresh metadata/source routes and output routing changed')
    require(prep['schema']=='baseline32k_small_SFT_native_early_capture_PREP_v4'
        and prep['job_label']=='baseline32k-small-SFT-native-early-capture-v4'
        and prep['output_routing']==dict(queue=str(OUTPUT_QUEUE),filesystem=str(OUTPUT_BASE)),
        'Exact fresh label and NVMe queue filesystem')
    require(prep['queue_source_rebind']==dict(path=str(QUEUE_SOURCE),prior_sha256=QUEUE_PREDECESSOR_SHA256,
        current_sha256=QUEUE_SOURCE_SHA256,retained_source=str(QUEUE_PREDECESSOR_SOURCE),
        exact_change='General queue timeout ceiling3600->7200; capture120s unchanged')
        and prep['source_sha256'][str(QUEUE_SOURCE)]==QUEUE_SOURCE_SHA256
        and all(prep['source_sha256'].get(k)==v for k,v in retained['source_sha256'].items()
            if k!=str(QUEUE_SOURCE)),
        'Only reviewed queue ceiling source rebind; every other predecessor pin unchanged')
    return prior.validate_plan(prep,plan)

admission=FunctionType(prior.admission.__code__,dict(vars(prior),ENTRY=ENTRY,PREP=PREP,AP=AP,
    guard=guard,validate_plan=validate_plan),'admission')
def queue_sources(plan):return guard.queue_sources(plan)
run=observer.private(old.run,None,EDITS,globals_override=dict(guard=guard,binding=binding,bind_native=bind_native))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.run:run(admission(args.plan),args.output)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"authority_calls":0}')
