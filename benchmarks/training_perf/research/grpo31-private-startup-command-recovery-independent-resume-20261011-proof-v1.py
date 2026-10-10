"""Focused independent source review; actual V3 wrapper with RAM launch boundary."""
import ast
import builtins
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
P = 'grpo31-private-startup-command-recovery-resume-20261011-'
OWN = 'grpo31-private-startup-command-recovery-independent-resume-20261011-'
R = 'grpo31-root-bounded-startup-resume-20261011-'
EXPECTED = {
    P+'parent-v1.py': (3209,'a421e27b6b8afa876560cc5104dcd1a90eddf028ec4ace01bc2684f8a41577fe'),
    P+'parent-preparation-v1.json': (57684,'93bc95e60a8c556a921617da685e9a1cfbda7ab9fda998ab1aea787b6ba265cd'),
    P+'proof-v1.py': (19436,'a3258975e4f3fd0b346e9e8c86f30defd6865446c7434358b3c855fc04f7ced6'),
    P+'proof-v1.json': (11605,'f39a5cc26536f6f5126fd7fa401692e351ca99951f0dab87fd140bde9ba53375'),
    P+'guide-v1.md': (3551,'447e35e3666143e995d255841c4c145a018c51cdceece9006e9efdcb111c716c'),
    R+'queue-wrapper-v3.py': (5939,'9ab517fedd5c70c6b8630e9225648cb80b897ad6151aa2d47f716880a1897f8f'),
}
BYTES = 0
PINS = {}


def raw(path):
    global BYTES
    path = Path(path); info = path.stat(); assert info.st_size <= 2**21
    value = path.read_bytes(); BYTES += len(value); assert BYTES <= 32*2**20
    pin = dict(path=str(path),bytes=len(value),sha256=hashlib.sha256(value).hexdigest())
    if path.name in EXPECTED: assert (pin['bytes'],pin['sha256']) == EXPECTED[path.name] and not info.st_mode & 0o222
    PINS[str(path)] = pin; return value


def load(path):
    m = ModuleType('_independent_command_source'); m.__file__ = str(path)
    exec(compile(raw(path),str(path),'exec'),vars(m)); return m


def main():
    assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    started=time.monotonic();audited=[0]
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','vllm','triton','transformers')
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(ROOT):
                assert path.suffix in ('.py','.json','.txt','.md','.cu','.cpp','.h','.cuh','.jinja')
                mode,flags=args[1],args[2]
                writing=flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC) or mode is not None and any(c in mode for c in 'wa+')
                if writing:assert path in (H/(OWN+'review-v1.json'),H/(OWN+'review-v1.md'))
                else:
                    size=path.stat().st_size;assert size<=2**21
                    audited[0]+=size;assert audited[0]<=32*2**20
    sys.addaudithook(audit)
    packet={name:raw(H/name) for name in EXPECTED}
    prep=json.loads(packet[P+'parent-preparation-v1.json']);author=json.loads(packet[P+'proof-v1.json'])
    assert author['passed'] is True and prep['source_proof_passed'] is True
    source_map=copy.deepcopy(prep['source_sha256']);assert len(source_map)==302
    # Freshly pin only the published source registry. No scan, payload or archive.
    for name,digest in source_map.items():assert hashlib.sha256(raw(ROOT/name)).hexdigest()==digest
    published={**source_map,str((H/(R+'queue-wrapper-v3.py')).relative_to(ROOT)):EXPECTED[R+'queue-wrapper-v3.py'][1]}
    for name in EXPECTED:published[str((H/name).relative_to(ROOT))]=EXPECTED[name][1]
    for name in ('proof-v1.py','cost-v1.json'):
        pin=PINS.setdefault(str(H/(OWN+name)),{})
        value=raw(H/(OWN+name));published[str((H/(OWN+name)).relative_to(ROOT))]=hashlib.sha256(value).hexdigest()
    gates=['All302 frozen predecessor/provider source hashes match; complete published review map plus actual wrapperV3']
    fixture=load(H/(P+'proof-v1.py'))
    tree=ast.parse(packet[P+'proof-v1.py']);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='chain')
    chain=ast.get_source_segment(packet[P+'proof-v1.py'].decode(),fn)
    # Replace the author's RAM wrapper reconstruction with the exact frozen V3.
    before="wrapper_path = H / (R + 'queue-wrapper-v2.py')"
    after="wrapper_path = H / (R + 'queue-wrapper-v3.py')"
    assert chain.count(before)==1;chain=chain.replace(before,after)
    block="""        code = wrapper_bytes.decode()
        before = "PARENT = HERE / '" + old_parent + "'"
        after = "PARENT = HERE / '" + P + "parent-v1.py'"
        assert code.count(before) == 1; code = code.replace(before, after)
        old_sha = 'a8453aea145afe2801f753ea9421eea682c046445416302dd35694258bfdd56a'
        new_sha = hashlib.sha256(parent_bytes).hexdigest()
        assert code.count(old_sha) == 1; code = code.replace(old_sha, new_sha)
        assert code.replace(new_sha, old_sha).replace(after, before).encode() == wrapper_bytes
        wrapper_bytes = code.encode(); wrapper_path = H / (P + 'RAM-queue-wrapper.py')"""
    replacement="""        prior_wrapper = read(H / (R + 'queue-wrapper-v2.py'))
        before = "PARENT = HERE / '" + old_parent + "'"
        after = "PARENT = HERE / '" + P + "parent-v1.py'"
        old_sha = 'a8453aea145afe2801f753ea9421eea682c046445416302dd35694258bfdd56a'
        new_sha = hashlib.sha256(parent_bytes).hexdigest()
        assert wrapper_bytes.decode().replace(new_sha, old_sha).replace(after, before).encode() == prior_wrapper"""
    assert chain.count(block)==1;chain=chain.replace(block,replacement)
    map_before='encoded(dict(source_review_passed=True, reviewed_source_sha256=prep[\'source_sha256\']))'
    map_after='encoded(dict(source_review_passed=True, reviewed_source_sha256=INDEPENDENT_PUBLISHED_MAP))'
    assert chain.count(map_before)==1;chain=chain.replace(map_before,map_after)
    inverse=chain.replace(map_after,map_before).replace(replacement,block).replace("wrapper_path = H / (R + 'queue-wrapper-v3.py')", "wrapper_path = H / (R + 'queue-wrapper-v2.py')")
    assert inverse==ast.get_source_segment(packet[P+'proof-v1.py'].decode(),fn)
    fixture.INDEPENDENT_PUBLISHED_MAP=published
    fixture.SOURCE_ALLOW={str(ROOT/k) for k in source_map}
    exec(compile(chain,str(H/(OWN+'proof-v1.py'))+':exactV3chain','exec'),vars(fixture))
    before_exec,before_argv=builtins.exec,sys.argv[:]
    calls=fixture.chain(True)
    assert builtins.exec is before_exec and sys.argv==before_argv
    assert calls.count(('before_lab_lock',))==1 and len([c for c in calls if c[0]=='approved_systemd_command'])==1
    assert next(i for i,c in enumerate(calls) if c[0]=='approved_systemd_command') < calls.index(('before_lab_lock',))
    argv=next(c[1] for c in calls if c[0]=='approved_systemd_command')
    gates.append('Real frozen physical wrapperV3→final parent.run→actual lease.launch→actual approved command→LOCK.open RAM sentinel; same published map')
    parent=load(H/(P+'parent-v1.py'));authority=parent.authority()
    assert authority._repaired_command_source.replace("'grpo31-private-startup-entry-recovery-resume-20261011-worker-v1.py'", "'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'")==authority._original_command_source
    assert parent._compiled.replace("PREFIX = '"+P+"'", "PREFIX = 'grpo31-private-startup-entry-recovery-resume-20261011-'")==parent._prior_compiled
    gates.append('Whole command function inverse only approved worker literal; original parent body only preparation prefix')
    manifest=json.loads(raw(fixture.MANIFEST));cpus=list(range(32,40));negative=[]
    try:authority._command_prior.owned_startup_command(manifest,cpus)
    except ValueError as e:assert str(e)=='Exact original actor manifest and separately root-allocated eight CPUs';negative.append('old_B_worker_literal')
    else:raise AssertionError('Old control did not reject')
    assert authority.owned_startup_command(manifest,cpus)[-len(manifest['command']):]==manifest['command']
    changes=[('old_worker',lambda m:m['command'].__setitem__(3,str(H/'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'))),
        ('worker_pin_absent',lambda m:m['source_sha256'].pop(str(parent.WORKER.relative_to(ROOT)))),
        ('worker_pin_wrong',lambda m:m['source_sha256'].__setitem__(str(parent.WORKER.relative_to(ROOT)),'0'*64)),
        ('manifest_lifetime',lambda m:m['resource_request'].__setitem__('timeout_seconds',300)),
        ('stop_lifetime',lambda m:m['resource_request'].__setitem__('timeout_stop_seconds',89)),
        ('CPU_threads',lambda m:m['resource_request'].__setitem__('cpu_threads',7)),
        ('RAM',lambda m:m['resource_request'].__setitem__('host_ram_peak_gib_estimate',63)),
        ('GPU_indices',lambda m:m['resource_request'].__setitem__('physical_gpu_indices',[1]))]
    for name,change in changes:
        changed=copy.deepcopy(manifest);change(changed)
        try:authority.owned_startup_command(changed,cpus)
        except ValueError:negative.append(name)
        else:raise AssertionError('Accepted '+name)
    gates.append('Actual command rejects old worker/missing or wrong sealed pin and resource/lifetime/GPU mutations')
    assert argv.count('--property=RuntimeMaxSec=300')==1 and '--property=RuntimeMaxSec=4500' not in argv
    assert all(k in argv for k in ('--property=TimeoutStopSec=90','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=Restart=no'))
    assert all('--setenv='+k+'=8' in argv for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    gates.append('Literal child300s/stop90/parent425s and original eight-CPU/math8/no-swap/kill/no-restart scopes retained')
    main_node=next(n for n in ast.parse(parent._compiled).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    assert '--execute' in ast.unparse(main_node)
    saved=sys.argv;sys.argv=[str(H/(P+'parent-v1.py'))]
    import contextlib,io
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:parent.main()
        assert json.loads(out.getvalue())['GPU_service_queue_actions']==0
    finally:sys.argv=saved
    gates.append('Physical parent default-off inert; no source/prelaunch guards relaxed')
    result=dict(schema='independent_grpo31_private_startup_command_recovery_source_review_v1',source_review_passed=True,blockers=[],
        gates=gates,negative_controls=negative,reviewed_source_sha256=published,
        packet={name:PINS[str(H/name)] for name in EXPECTED},preparation=PINS[str(H/(P+'parent-preparation-v1.json'))],
        author_proof_reused=dict(pin=PINS[str(H/(P+'proof-v1.json'))],gates=7,negative_controls=10),
        approved_command=argv,exact_actual_wrapper_V3_executed=True,before_LAB_lock_state_reservation_systemd=True,
        scope='Full real source chain with strict retained manifest/permit metadata and RAM observational/model-header preflight adapters; approved command executes real guards. No actual runtime authority or startup earned.',
        resource=dict(CPU_affinity=[45],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-started,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,audited_source_metadata_bytes=audited[0]),
        actual=dict(model_header_DSO_trace_archive_bytes=0,GPU_calls=0,framework_imports=0,LAB_locks=0,LAB_state_reads=0,
            services=0,leases=0,queue_actions=0,root_authority_issued=False),
        qualification=dict(actual_startup=False,fit=False,M1=False,whole_GRPO_cycle=False,numerical=False,performance=False))
    with (H/(OWN+'review-v1.json')).open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    (H/(OWN+'review-v1.md')).write_text('SOURCE PASS: actual frozen wrapper V3 reaches the approved command and stops at the RAM LAB-lock boundary. Exact worker literal/preparation namespace inverse and all302 provider pins passed. Original resource, native/model admission and owned cleanup source remain unchanged; actual startup, fit, M1, whole cycle and quality remain held. No actual locks, LAB state, services, GPU, framework, model/header/DSO/archive/trace bytes.\n')
    print(json.dumps(dict(source_review_passed=True,gates=len(gates),negatives=len(negative),source_bytes=audited[0],wall=result['resource']['wall_seconds'])))


if __name__=='__main__':main()
