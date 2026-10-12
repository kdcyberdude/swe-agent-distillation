"""Default-off root-only manifest preparation; issues no authority or dispatch."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import stat
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');HERE=ROOT/'benchmarks/training_perf/research'
PREFIX='baseline32k-vllm-batch-'
PREPARATION=HERE/(PREFIX+'dispatch-preparation-v2.json')
CURRENT=HERE/'baseline32k-vllm-batch-current-authority-v2.py'
CURRENT_SHA='2b9c49a8fd0af8c979a450dd87841e2ea222ab016323efcfa8edc95b7e044306'
ASSEMBLY=HERE/'baseline32k-vllm-batch-assembly-v2.py'
ASSEMBLY_SHA='213dce481b3913dd1b4cacf99d3bda5763412693f2446f24966a9f1023e0387d'
PARENT_PREP=HERE/'baseline32k-vllm-batch-parent-preparation-v2.json'
PARENT_PREP_SHA='1e96a2b61278445f7578a7eaed5eab3d1aa6fb7f43fcadad072c9a849ca90c86'
PRIVATE_PREP=dict(path=str(HERE/'baseline32k-vllm-batch-preparation-v2.json'),
    bytes=85972,sha256='f4d15908b276c2a3b418c8a8104977c43578e95b4a59d34a14f8d3c43b4c232e')

def require(ok,message):
    if not ok:raise ValueError(message)

def pinned(path,expected=None,cap=2**21):
    path=Path(path);info=path.lstat()
    require(path.is_absolute() and path==path.resolve() and not path.is_symlink()
        and stat.S_ISREG(info.st_mode) and 0<info.st_size<=cap,'Canonical bounded source/authority before read')
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    require(len(raw)==info.st_size and len(raw)<=cap and (expected is None or digest==expected),'Exact pinned bytes/SHA')
    return raw,dict(path=str(path),bytes=len(raw),sha256=digest)

def current():
    raw,_=pinned(CURRENT,CURRENT_SHA);original=raw.decode()
    before='def build_current_manifest(admission_spec):';after='def build_current_manifest(admission_spec,runtime_spec):'
    call_before='manifest = assembly.build(admission_spec)';call_after='manifest = assembly.build(admission_spec,runtime_spec)'
    require(original.count(before)==original.count(call_before)==1,'Two exact current manifest seams')
    compiled=original.replace(before,after).replace(call_before,call_after)
    require(compiled.replace(call_after,call_before).replace(after,before)==original,'Whole current builder inverse except second runtime authority')
    tree=ast.parse(compiled);entry=tree.body.pop()
    require(isinstance(entry,ast.If) and ast.unparse(entry.test)=="__name__ == '__main__'",'Current helper final entry')
    module=ModuleType('_private_root_M1_current_builder');module.__file__=str(CURRENT)
    exec(compile(tree,str(CURRENT)+':private_M1_runtime_argument','exec'),module.__dict__)
    module.ASSEMBLY=ASSEMBLY;module.ASSEMBLY_SHA=ASSEMBLY_SHA
    module._original_source=original;module._compiled_source=compiled
    return module

def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    output=Path(output)
    require(type(manifest_id) is str and manifest_id.startswith('RESUMHEADPP1') and manifest_id.isalnum()
        and type(port) is int and 1024<=port<=65535
        and output==ROOT/'grpo_workstation_lab/experiments'/manifest_id/'manifest.json'
        and output==output.resolve(),'Exact fresh original actor manifest ID/port/output')
    builder=current();prior=builder.load(builder.PRIOR,builder.PRIOR_SHA)
    raw,ref=prior.metadata(Path(startup_ref['path']),startup_ref['sha256']);require(ref==startup_ref,'Exact externally issued startup authority')
    startup=json.loads(raw)
    require(startup['actor_manifest_path']==str(output) and startup['port']==port
        and startup['private_preparation']==PRIVATE_PREP,'Original startup ID/port/output and exact new private PREP authority binding')
    # Actual original model/header/source builder executes only under root authority.
    result=builder.build_current_manifest(startup_ref,runtime_ref)
    raw,parent_ref=pinned(PARENT_PREP,PARENT_PREP_SHA);parent=json.loads(raw)
    raw,prep_ref=pinned(PREPARATION);prep=json.loads(raw)
    require(prep['schema']=='grpo31_original_K6_native_M2_root_dispatch_source_preparation_v1'
        and prep['default_off'] is True and prep['source_proof_passed'] is True and prep['dispatch_ready'] is False
        and prep['runtime_parent_preparation']==parent_ref,'Held reviewed exact dispatch preparation')
    source=dict(parent['source_sha256']);source[str(PARENT_PREP.relative_to(ROOT))]=parent_ref['sha256']
    for path,digest in prep['source_sha256'].items():
        require(path not in source or source[path]==digest,'No conflicting reviewed source union')
        source[path]=digest
    result=builder.current_source_union(result,source)
    result['source_sha256'][str(PREPARATION.relative_to(ROOT))]=prep_ref['sha256']
    require(result['private_actor_startup']['admission']==startup_ref
        and result['original_native_M2']['admission']==runtime_ref
        and result['resource_request']['ports']==[port]
        and result['resource_request']['artifact_root']==str(output.parent),'Exact two external authorities and owned manifest resource identity')
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble',action='store_true');parser.add_argument('--startup-admission');parser.add_argument('--runtime-admission')
    parser.add_argument('--manifest-id');parser.add_argument('--port',type=int);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.assemble:
        require(not any((args.startup_admission,args.runtime_admission,args.manifest_id,args.port,args.output)),'Default-off has no authority inputs')
        print(json.dumps(dict(status='DEFAULT_OFF_ORIGINAL_M1_ROOT_MANIFEST_PREPARATION',authority_issued=False,actor_launches=0)));return
    require(args.startup_admission and args.runtime_admission and args.manifest_id and args.port and args.output,'Two existing root authorities and exact identity required')
    _,startup=pinned(args.startup_admission,cap=65536);_,runtime=pinned(args.runtime_admission,cap=65536)
    manifest=build_current_manifest(startup,runtime,args.manifest_id,args.port,args.output)
    require(not args.output.exists() and not args.output.is_symlink(),'Create-only fresh sealed manifest')
    args.output.parent.mkdir(mode=0o700)
    info=args.output.parent.lstat()
    require(info.st_uid==os.getuid() and stat.S_IMODE(info.st_mode)==0o700,'Owned private manifest directory')
    raw=json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
    require(len(raw)<=2**20,'Manifest1MiB cap')
    fd=os.open(args.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream:
        require(stream.write(raw)==len(raw),'Complete sealed manifest write');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(path=str(args.output),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),authority_issued=False,actor_launches=0)))


_fresh_original_build_current_manifest=build_current_manifest
def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    global PARENT_PREP_SHA,PRIVATE_PREP
    refs=current().current_bindings()
    PARENT_PREP_SHA=refs['parent_preparation']['sha256']
    PRIVATE_PREP=refs['private_preparation']
    require(PRIVATE_PREP['path']==str(HERE/(PREFIX+'preparation-v2.json')) and refs['parent_preparation']['path']==str(PARENT_PREP),'Exact fresh v2 metadata routes')
    return _fresh_original_build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output)

if __name__=='__main__':main()
