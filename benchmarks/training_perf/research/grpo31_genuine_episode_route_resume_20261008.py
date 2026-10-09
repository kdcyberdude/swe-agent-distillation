"""Default-off single-attempt routing; real live services remain a prerequisite.

The original episode/grader/native-density/cleanup functions retain their code
objects. Only their private common namespace uses the existing strict PP1/PP3
dispatcher. This helper neither launches a service nor assembles a K=6 group.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import FunctionType, SimpleNamespace

ROOT=Path(__file__).resolve().parents[3]
ADAPTERS=ROOT/'grpo_workstation_lab/adapters'
PINS={
    'fresh_grounded_K6_group_entry_v1.py':'d21fe32217283f50ce6ba9f524d28be5db884afe044a85051d631186751f7c91',
    'native_current_policy_geometry_dispatch_v1.py':'9b7a391f4c22a78a5916c56220ccb9c1b368d669a521fb6be6f7a9a17369de70',
    'single5090_native_policy_geometry_v1.py':'fb0869d8b6e9822cb1bb1a1680a256446a7fcb473864779a3110c9e98ee90018',
    'fresh_grounded_K6_capture_PP1_v1.py':'383337d501d71ab22e5f5294cfe89bc1ae1dbafeea359b7674bb15d2d4709894',
}


def routed_entry():
    for name,digest in PINS.items():
        if hashlib.sha256((ADAPTERS/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Original grounded source changed: '+name)
    sys.path[:0]=[str(ADAPTERS),str(ROOT/'grpo_workstation_lab/orchestration'),str(ROOT/'benchmarks')]
    import fresh_grounded_K6_group_entry_v1 as original
    import native_current_policy_geometry_dispatch_v1 as common
    return bind_original(original,common)


def bind_original(original,common):
    """Pure namespace seam; runtime loader supplies unchanged original modules."""
    namespace=dict(original.__dict__,c=common)
    for name,value in original.__dict__.items():
        if isinstance(value,FunctionType) and value.__globals__ is original.__dict__:
            bound=FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)
            bound.__kwdefaults__=value.__kwdefaults__
            namespace[name]=bound
    return SimpleNamespace(original=original,common=common,namespace=namespace,
        run_attempt=namespace['run_attempt'],validate_episode=namespace['validate_episode'])


def single_attempt(route,manifest,index,deadline):
    """Called only by a later root-admitted bounded service/queue supervisor."""
    c=route.common
    c.validate_binding(manifest['binding'])
    c.require(manifest['binding']['schema_version']==2 and manifest['binding']['policy']['version']=='base'
        and manifest['binding']['policy']['alias']==c.MODEL,'Exact original PP1 BASE episode required')
    expected={'episode_timeout_seconds':1800,'retry_count':0,'proposal_output_max_tokens':2048,
        'rendered_memory_max_tokens':8192,'combined_context_tokens':32768,'safety_margin':256}
    c.require(all(manifest.get(k)==v for k,v in expected.items()),'Original episode/context objective changed')
    rows=manifest['episodes']
    c.require(type(index) is int and 0<=index<6 and len(rows)==6
        and [row['attempt_index'] for row in rows]==list(range(6))
        and len({row['seed'] for row in rows})==6,'All six original prespecified attempts must remain pending')
    row=rows[index]
    c.require(Path(row['argv'][1]).resolve()==ADAPTERS/'fresh_grounded_K6_capture_PP1_v1.py',
        'Existing original strict geometry capture runner required')
    c.train_task(row['instance_id'])
    c.require(row['instance_id']==manifest['instance_id'],'Original TRAIN task changed')
    remaining=deadline-time.monotonic()
    c.require(1920<=remaining<=2100,'Bounded single original1800s attempt and cleanup margin required')
    return route.run_attempt(row,manifest,deadline)


if __name__=='__main__':
    print(json.dumps({'status':'DEFAULT_OFF_SOURCE_ROUTE_ONLY','GPU_calls':0,'service_launches':0,
        'episode_attempts':0,'optimizer_admission':False,'K6_admission':False,
        'required_runtime_dependency':'Fresh root-owned PP1 actor and real frozen PP3 compactor live bindings; later admitted bounded supervisor.'}))
