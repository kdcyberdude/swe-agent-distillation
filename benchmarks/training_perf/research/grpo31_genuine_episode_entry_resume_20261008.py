"""One original1800s grounded attempt; six original rows remain the denominator."""
import argparse
import ast
from pathlib import Path
import sys
import time
from types import FunctionType

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
GROUP=ROOT/'grpo_workstation_lab/adapters/fresh_grounded_K6_group_entry_v1.py'
BUILD=ROOT/'grpo_workstation_lab/orchestration/launch_fresh_grounded_K6_parent_v1.py'
CAPTURE=HERE/'grpo31_genuine_capture_resume_20261008.py'


def build_original(args,binding,common,parent):
    """Execute unchanged original build body with only current runner namespace."""
    import copy
    tree=ast.parse(BUILD.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build')
    namespace=dict(c=common,parent=parent,ROOT=ROOT,LAB=ROOT/'grpo_workstation_lab',RUNNER=CAPTURE,
        ENTRY=Path(__file__).resolve(),copy=copy,re=__import__('re'),Path=Path)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(BUILD),'exec'),namespace)
    return namespace['build'](args,binding)


def group_namespace(original,common):
    namespace=dict(original.__dict__,c=common)
    for name,value in original.__dict__.items():
        if isinstance(value,FunctionType) and value.__globals__ is original.__dict__:
            bound=FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)
            bound.__kwdefaults__=value.__kwdefaults__;namespace[name]=bound
    return namespace


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path)
    parser.add_argument('--index',type=int);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","episode_attempts":0,"GPU_calls":0}');return
    import json,os,subprocess
    import grpo31_genuine_authority_resume_20261008 as authority
    sys.path[:0]=[str(authority.ADAPTERS),str(authority.LAB/'orchestration'),str(ROOT/'benchmarks')]
    import fresh_grounded_K6_group_entry_v1 as original
    manifest=authority.read(args.manifest);common=authority.common_namespace()
    common.validate_binding(manifest['binding'])
    authority.require(args.manifest.resolve()==Path(manifest['resource_request']['artifact_root'])/'manifest.json'
        and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==2
        and manifest['episode_timeout_seconds']==1800 and manifest['retry_count']==0
        and len(manifest['episodes'])==6 and args.index==manifest['bounded_attempt_index']==0,
        'Exact original one-attempt manifest/CPU/noCUDA/denominator required')
    for name,digest in manifest['source_sha256'].items():authority.require(authority.sha(authority.ROOT/name)==digest,'Episode source changed: '+name)
    bounds=authority.read(args.manifest.parent/'parent_episode_effective_bounds_v1.json')
    authority.require(bounds['process_MemoryMax_bytes']==4*2**30 and bounds['Docker_memory_limit_bytes']==8*2**30
        and bounds['Docker_slots']==1,'Original controller/Docker caps required')
    unit=manifest['unit']
    authority.require(unit in Path('/proc/self/cgroup').read_text() and os.environ.get('INVOCATION_ID'),
        'Actual owned episode cgroup/invocation required')
    properties=dict(line.split('=',1) for line in subprocess.check_output(['systemctl','--user','show',unit,
        '-p','MemoryMax','-p','MemorySwapMax','-p','CPUQuotaPerSecUSec','-p','KillMode','-p','Restart'],
        text=True,timeout=8).splitlines())
    authority.require(properties.get('MemoryMax')==str(4*2**30) and properties.get('MemorySwapMax')=='0'
        and properties.get('CPUQuotaPerSecUSec')=='2s' and properties.get('KillMode')=='control-group'
        and properties.get('Restart')=='no','Actual original episode process limits differ')
    authority.write(args.manifest.parent/'actual-episode-properties.json',dict(actual_properties=properties,
        invocation_id=os.environ['INVOCATION_ID'],CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES=''))
    deadlines=authority.read(args.manifest.parent/'attempt-lifetime-admission.json')
    deadline=deadlines['attempt_deadline_monotonic']
    authority.require(1920<=deadline-time.monotonic()<=2100,'Original attempt/validation/cleanup margin required')
    ns=group_namespace(original,common)
    result=ns['run_attempt'](manifest['episodes'][args.index],manifest,deadline)
    authority.write(args.manifest.parent/'bounded-episode-result.json',dict(schema='grpo31_original_one_attempt_result_v1',
        result=result,planned_group_denominator=6,completed_attempts=1,optimizer_admission=False,K6_admission=False,
        full_cycle_admission=False,source_function_code_unchanged=True))
    if result['status']!='complete':raise ValueError('Original episode failed; failure remains counted')


if __name__=='__main__':main()
