"""Focused identity successor proof; unchanged source controls are reused."""
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-owner-ready-root-dispatch-prep-resume-20261011-'
R='grpo31-original-M1-owner-ready-recovery-resume-20261011-'
Q='grpo31-original-M1-root-dispatch-prep-resume-20261011-'
OLD='grpo31-original-M1-runtime-next-resume-20261011-'
OUT=H/(P+'proof-v1.json');PINS={};READ=0

def read(path):
    global READ
    path=Path(path);before=path.stat();assert 0<before.st_size<=2**21
    raw=path.read_bytes();after=path.stat()
    assert len(raw)==before.st_size and (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    READ+=len(raw);assert READ<=32*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());return raw

def load(path):
    module=ModuleType('_compiler_ready_dispatch_source_proof');module.__file__=str(path)
    exec(compile(read(path),str(path),'exec'),vars(module));return module

def main():
    assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.alarm(120);began=time.monotonic();audited=[0]
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','vllm','triton','transformers')
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(ROOT):
                mode,flags=args[1],args[2];writing=flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC) or mode and any(k in mode for k in 'wa+')
                if writing:assert path==OUT
                else:
                    assert path.suffix in ('.py','.json','.md') and not path.is_relative_to(ROOT/'models')
                    size=path.stat().st_size;assert size<=2**21;audited[0]+=size;assert audited[0]<=32*2**20
    sys.addaudithook(audit)
    helper=load(H/(P+'helper-v1.py'));wrapper=load(H/(P+'wrapper-v1.py'))
    changes=[(P,Q),(R,OLD),
        ('011cfbb283ac1189309e043428e90810653cbba83d124353fd0722d9043e89d7','9af13aa07932e640495dab52d561bc8f3082085153fe820549cdb6f8748556a6'),
        ('785f1b40781ff20e7ab03a656854ff282044dd0da44f3414beef7776b1eef928','72e37f52697bff7aa491ae25480c0b81cb4eeb0dc14f9dda424d3269ae6f8ad6'),
        ('bytes=70505','bytes=64082'),
        ('6f821e088c4ef8d12bf200d73eb6cd7975baf851b7b98ac66d17a4455a5d7297','63d769e0b1c994400313c491e085dc4bb56af7d47ee8c653e5e0d66dd1025d0d'),
        ('af4a39b238c19051e691ad2018b0ac94ff0abe31a861edd8f80726982fcb6f7b','9a508141ec2eaa36871a400a90c9ce2407c574e59f86c7bca862a9600e52cae9')]
    for name in ('helper-v1.py','wrapper-v1.py'):
        current=read(H/(P+name)).decode()
        for before,after in changes:current=current.replace(before,after)
        assert current==read(H/(Q+name)).decode()
    reused=load(H/(Q+'proof-v1.py'));reused.P=P;reused.R=R;reused.read=read;reused.load=load;reused.PINS=PINS
    runtime_proof=load(H/(OLD+'proof-v1.py'));runtime_proof.P=R;runtime_proof.read=read;runtime_proof.load=load;runtime_proof.PINS=PINS
    count=reused.builder_entry(helper,runtime_proof)
    text=read(H/(Q+'proof-v1.py')).decode()
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='wrapper_entry')
    source=ast.get_source_segment(text,node)
    before="    path=H/(R+'proof-v1.py');text=read(path).decode()"
    after="    path=H/('"+OLD+"proof-v1.py');text=read(path).decode()"
    assert source.count(before)==1;source=source.replace(before,after)
    exec(compile(source,str(H/(P+'proof-v1.py'))+':frozen_wrapper_fixture','exec'),vars(reused))
    command=reused.wrapper_entry(runtime_proof)
    saved=sys.argv
    try:
        for target in (helper,wrapper,load(H/('grpo31-original-M1-compiler-ready-root-dispatch-prep-resume-20261011-Dynamo-CPU-v2.py'))):
            sys.argv=[target.__file__]
            with contextlib.redirect_stdout(io.StringIO()) as stream:target.main()
            assert 'DEFAULT_OFF' in stream.getvalue()
    finally:sys.argv=saved
    prep=json.loads(read(H/(P+'preparation-v1.json')))
    parent=json.loads(read(H/(R+'parent-preparation-v1.json')))
    for path,digest in parent['source_sha256'].items():assert prep['source_sha256'][path]==digest
    for name,spec in prep['packet'].items():assert read(spec['path']) and PINS[spec['path']]==spec
    cpu=json.loads(read(H/('grpo31-original-M1-compiler-ready-root-dispatch-prep-resume-20261011-root-Dynamo-CPU-result-v2.json')))
    assert cpu['passed'] is True and cpu['all_outputs_exact'] is True and cpu['registered_copy_CPU_and_fake_dispatch'] is True
    assert '_m1_snapshot' in cpu['old_guard_error'] and 'AttributeError' in cpu['old_guard_error']
    assert cpu['native_vLLM_Marlin_FULLgraph_qualified'] is False and cpu['actual_operands'] is False
    result=dict(schema='grpo31_original_M1_owner_ready_dispatch_CPU_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
        gates=['Whole helper/wrapper predecessor inverse: owned names and exact compiler-ready provider pins only',
            'Real current helper/new assembly authority/source union and exact private-PREP70505B; model/header primitive explicitly RAM',
            'Actual helper physical argv/parser creates only one RAM fresh0600 manifest; no authority or dispatch',
            'Actual wrapper physical argv→new parent.run→lease.launch→owned command→pre-LAB-lock sentinel',
            'Inherited port/output/body2048/cap/source/command/resource negatives retained; no native arithmetic rerun',
            'Full new parent source-map retention and all imported old fixture/helper/wrapper providers bound',
            'Default-off system-Python coordinator entries; no framework import/service/queue/lease operations',
            'Exact actual root CPU outer/inlined compiler-origin receipt; native vLLM/Marlin/capture holds retained'],
        negative_controls=reused.NEG,reused_prelaunch_negative_controls=5,approved_command=command,
        represented_manifest_source_count=count,source_and_metadata_pins=PINS,
        actual_CPU_compiler_origin_receipt=PINS[str(H/('grpo31-original-M1-compiler-ready-root-dispatch-prep-resume-20261011-root-Dynamo-CPU-result-v2.json'))],
        fixture_scope='Existing frozen source-only helper/physical wrapper fixtures with new exact provider identities. All actual command and source predicates execute; model/header, authority, I/O, lock/process/lease primitives are explicit RAM collaborators.',
        resource=dict(CPU_affinity=[43],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_read_bytes=audited[0],
            framework_GPU_header_DSO_payload_archive_lock_service_queue_lease_actions=0),
        dispatch_ready=False,qualification=dict(actual_request=False,actual_graph_operands=False,native_FULLgraph=False,calibration=False,fit=False,wholecycle=False,gain=False))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=len(result['gates']),negatives=reused.NEG,resource=result['resource'])))

if __name__=='__main__':main()
