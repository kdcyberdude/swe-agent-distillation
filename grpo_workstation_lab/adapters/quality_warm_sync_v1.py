"""Fresh four-request neutral sync on the unchanged warm long32k actor."""
import time
from types import FunctionType
import postupdate27_sync_probe_v2 as frozen
import long32k_summary_actor_v1 as actor
from live_sampler_binding_v2 import bind_captured_completion

for name,value in frozen.__dict__.items():
    if not name.startswith('__') and name!='actor':globals()[name]=value
UNIT='grpo-lab-qualitywarmactorsync1.service'
EXPERIMENT_ID='QUALITYWARMACTORSYNC1'
_SCOPE={**frozen.__dict__,'actor':actor,'bind_captured_completion':bind_captured_completion}
service_gate=FunctionType(frozen.service_gate.__code__,_SCOPE)
_native_join=FunctionType(frozen.join.__code__,_SCOPE)


def join(manifest,body,response):
    output=Path(manifest['resource_request']['artifact_root'])
    digest=hashlib.sha256(response['id'].encode()).hexdigest()
    save(output/f'http-response-{digest}.json',{'request':body,'response':response})
    deadline=time.monotonic()+10
    while True:
        service_gate(manifest)
        try:return _native_join(manifest,body,response)
        except (FileNotFoundError,json.JSONDecodeError):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise
            time.sleep(min(.05,remaining))


assert frozen.run.__code__.co_consts.count('POSTUPDATESYNCPROBE27V1')==1
assert frozen.run.__code__.co_consts.count('http://127.0.0.1:8026/v1')==1
run=FunctionType(frozen.run.__code__.replace(co_consts=tuple(
    EXPERIMENT_ID if v=='POSTUPDATESYNCPROBE27V1' else
    'http://127.0.0.1:8028/v1' if v=='http://127.0.0.1:8026/v1' else v
    for v in frozen.run.__code__.co_consts)),globals(),'run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True);args=parser.parse_args()
    FunctionType(_owner_gate.__code__,{**_owner_gate.__globals__,'UNIT':UNIT})(args.manifest.resolve().parent)
    print(json.dumps(run(args.manifest.resolve())),flush=True)
