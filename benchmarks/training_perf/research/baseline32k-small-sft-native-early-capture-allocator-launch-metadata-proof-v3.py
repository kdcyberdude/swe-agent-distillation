"""Execute exact queue environment/controller ingress fragments with CPU stubs."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v2')
controller=__import__('baseline32k-small-sft-native-early-capture-controller-v2')
HERE,ROOT=worker.HERE,worker.ROOT
OUTPUT=HERE/'baseline32k-small-sft-native-early-capture-allocator-launch-metadata-proof-v3.json'

def compile_nodes(nodes):return compile(ast.Module(body=nodes,type_ignores=[]),'<actual CPU ingress fragment>','exec')
def assignment(node,name):return isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)

def prove():
    queue_path=ROOT/'benchmarks/training_perf/gpu_queue.py';queue_tree=ast.parse(queue_path.read_text())
    validate=next(n for n in queue_tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    pos=next(i for i,n in enumerate(validate.body) if assignment(n,'environment'))
    validate_environment=compile_nodes(validate.body[pos:pos+2])
    launch=next(n for n in ast.walk(queue_tree) if isinstance(n,ast.FunctionDef) and n.name=='launch')
    body=next(n for n in launch.body if isinstance(n,ast.Try)).body
    first=next(i for i,n in enumerate(body) if assignment(n,'env'))
    last=next(i for i,n in enumerate(body[first:],first) if assignment(n,'log'))
    launch_environment=compile_nodes(body[first:last])
    source=inspect.getsource(controller.old.main)
    for old,new,count in controller.EDITS:
        assert source.count(old)==count;source=source.replace(old,new)
    function=ast.parse(source).body[0]
    pos=next(i for i,n in enumerate(function.body) if assignment(n,'environment'))
    controller_environment=compile_nodes(function.body[pos:pos+4])
    namespace={};exec(compile_nodes([function]),namespace)
    assert namespace['main'].__code__.co_code==controller.main.__code__.co_code
    assert namespace['main'].__code__.co_names==controller.main.__code__.co_names
    prep=worker.read(worker.PREP)
    inherited={'PYTORCH_ALLOC_CONF':'wrong inherited setting','PYTORCH_CUDA_ALLOC_CONF':'wrong inherited alias'}
    results=[]
    cases=[('required',{'PYTORCH_ALLOC_CONF':'expandable_segments:True'},True),
        ('missing',{},False),('wrong',{'PYTORCH_ALLOC_CONF':'expandable_segments:False'},False),
        ('deprecated_only',{'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'},False),
        ('deprecated_also_present',{'PYTORCH_ALLOC_CONF':'expandable_segments:True','PYTORCH_CUDA_ALLOC_CONF':'max_split_size_mb:64'},False)]
    for name,proposed,expected in cases:
        job=dict(gpus=list(range(6)),cpu_threads=26,worker_threads=1,environment=proposed)
        exec(validate_environment,{'job':job})
        namespace=dict(os=SimpleNamespace(environ=dict(inherited)),job=job,UUIDS=prep['GPU_UUIDs'])
        exec(launch_environment,namespace);env=namespace['env']
        try:
            exec(controller_environment,dict(os=SimpleNamespace(environ=env),worker=SimpleNamespace(require=worker.require),plan=prep))
            actual=True;error=None
        except ValueError as caught:actual=False;error=str(caught)
        assert actual is expected
        results.append(dict(name=name,prospective_manifest_environment=proposed,controller_predicates_pass=actual,
            actual_error=error,allocator_after_queue={k:v for k,v in env.items() if k.startswith('PYTORCH_')}))
    job=dict(gpus=list(range(6)),cpu_threads=26,worker_threads=1,env={'PYTORCH_ALLOC_CONF':'expandable_segments:True'})
    exec(validate_environment,{'job':job})
    namespace=dict(os=SimpleNamespace(environ=dict(inherited)),job=job,UUIDS=prep['GPU_UUIDs'])
    exec(launch_environment,namespace)
    try:exec(controller_environment,dict(os=SimpleNamespace(environ=namespace['env']),worker=SimpleNamespace(require=worker.require),plan=prep))
    except ValueError:results.append(dict(name='wrong_manifest_key_env',ignored_by_actual_queue=True,controller_predicates_pass=False))
    else:raise AssertionError('Unsupported env field unexpectedly satisfied actual allocator ingress')
    for bad in [{'PYTORCH_ALLOC_CONF':True},{'CUDA_VISIBLE_DEVICES':'GPU6'}]:
        try:exec(validate_environment,{'job':{'environment':bad}})
        except ValueError:results.append(dict(name='invalid_queue_environment',rejected=True))
        else:raise AssertionError('Actual queue validation did not reject malformed environment')
    assert controller.main.__globals__['WORKER']==worker.ENTRY
    assert worker.run.__globals__['guard'] is worker.guard
    assert worker.admission.__globals__['AP']==worker.AP and worker.admission.__globals__['PREP']==worker.PREP
    assert all(getattr(worker.guard,name).__globals__['ENTRY']==worker.ENTRY
        and getattr(worker.guard,name).__globals__['AP']==worker.AP and getattr(worker.guard,name).__globals__['PREP']==worker.PREP
        for name in ('rank_leases','queue_sources','review_sources'))
    directory=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-early-capture-v2'
    closed_job=worker.read(directory/'job.json');closed_launch=worker.read(directory/'launch.json');receipt=worker.read(directory/'receipt.json')
    assert receipt['exit_code']==1 and 'environment' not in closed_job
    assert not any(k in closed_launch['environment'] for k in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF'))
    paths=[Path(__file__),queue_path,Path(controller.old.__file__),Path(worker.__file__),Path(controller.__file__),
        HERE/'baseline32k-small-sft-native-early-capture-root-v2.py',directory/'job.json',directory/'launch.json',directory/'receipt.json',directory/'log.txt']
    return dict(schema='baseline32k_native_capture_allocator_launch_metadata_proof_v3',passed=True,
        scope='Actual extracted queue/environment validation and current v2 controller prelaunch predicates; CPU dictionaries only, no lease/owner/authority/process/GPU/framework calls.',
        source_sha256={str(path):worker.sha(path) for path in paths},cases=results,
        required_manifest_field={'environment':{'PYTORCH_ALLOC_CONF':'expandable_segments:True'}},
        deprecated_alias='Do not put PYTORCH_CUDA_ALLOC_CONF in manifest.environment. Queue removes both inherited allocator variables before applying this exact field.',
        smallest_root_producer_delta='Add environment={"PYTORCH_ALLOC_CONF":"expandable_segments:True"} to the fresh manifest dict. The field is environment, not env. Preserve controller/worker/native allocator predicates.',
        queue_environment_semantics='Inherited allocator variables are removed; manifest.environment is then applied. Both variables were absent in the actual closed launch record, independently confirming the failure.',
        existing_v2_routes_valid=True,fresh_retry_dependency='AP2/manifest2/label2 remain immutable. Root must issue fresh AP3/label3 and matching metadata namespace routes, with identical native math.',
        original_worker_limits=[100,110,120],native_training_consumed=False,
        framework_calls=0,GPU_calls=0,authority_calls=0,tensor_payload_reads=0)

if __name__=='__main__':worker.write(OUTPUT,prove())
