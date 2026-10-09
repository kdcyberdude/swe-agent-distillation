"""Seal held one-trace scalar extraction and source-only positive/negative tests."""
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2];STEM='sft31-record-param-comms-resume-20261009-';started=time.monotonic()
assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and resource.getrlimit(resource.RLIMIT_AS)[0]<=128*2**20


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


reader=HERE/'sft31_record_param_comms_reader_resume_20261009_v1.py';tree=ast.parse(reader.read_text());compile(tree,str(reader),'exec')
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('require','scalar','collect')]
namespace={'Counter':Counter,'json':json,'math':math}
exec(compile(ast.Module(body=functions,type_ignores=[]),'executed-scalar-filter-and-collect','exec'),namespace)
event={'name':'record_param_comms','cat':'user_annotation','ph':'X','ts':1.,'dur':2.,'pid':4,'tid':5,
    'args':{'Collective name':'all_gather','In msg nelems':64,'Out msg nelems':384,'dtype':'BFloat16','Group size':6,'Group ranks':[0,1,2,3,4,5]}}
result=namespace['collect'](iter([{'name':'ignored'},event]));assert result['record_count']==1 and result['records'][0]['args']==event['args']
assert result['scalar_arg_key_record_counts']==dict.fromkeys(event['args'],1)
assert namespace['scalar']([[[[0]]]]) is False and namespace['scalar'](float('nan')) is False
try:namespace['collect'](iter([]))
except ValueError:pass
else:raise AssertionError('Missing args silently inferred')
proof=HERE/(STEM+'source-proof-v1.json');write(proof,{'status':'BOUNDED_SCALAR_EXTRACTOR_SOURCE_PASS','reader':{'path':str(reader),'sha256':sha(reader)},
    'positive':'Exact event-local scalar/list args retained; values never used as Counter increments.',
    'negative':'No records fails; nonfinite/depth/length violations remain omitted explicit keys; no absent collective sizes fabricated.',
    'source_parser':'Exact frozen trace_events AST, unmodified 1MiB reads/8MiB header/16MiB event bounds; full identity and512MiB file bound at authorized runtime.',
    'scope':'No actual trace read, numerical/profile result, model/tensor payload, framework import or GPU call.',
    'CPU':{'core':46,'math_threads':1,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-started}})
paths=[reader,Path(__file__).resolve(),proof,HERE/'e2b_pointer_profile_readout_v2_resume_20261008.py',
    HERE/'sft31_host_layout_critical_profile_resume_20261008_readout_v4.py',
    ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/include/torch/csrc/distributed/c10d/ParamCommsUtils.hpp']
source={str(p):sha(p) for p in paths}
prep={'schema':'held_one_actual_rank_collective_scalar_extraction_v1','default_off':True,'dispatch_allowed':False,
    'reader':{'path':str(reader),'sha256':sha(reader)},'actual':None,'source_sha256':source,
    'resources':{'CPU':1,'math_threads':1,'AS_bytes':256*2**20,'RSS_bytes':256*2**20,'worker_seconds':110,'outer_seconds':120,'output_bytes':2*2**20,'GPU':[]},
    'contract':'Predeclared rank0 same complete-update trace only;512MiB trace/2M total streamed events/512 collective records/64KiB record. Output keeps exact actual args and omissions; size interpretation and logical-byte conversion are subsequent source review, never hardware counters.'}
prep_path=HERE/(STEM+'preparation-v1.json');write(prep_path,prep)
ap=HERE/(STEM+'admitted-plan-v1.json');output=HERE/(STEM+'result-v1.json')
mf={'label':'sft31_record_param_comms_resume_20261009_v1','kind':'cpu','gpus':[],
    'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(reader),'--run','--plan',str(ap),'--output',str(output)],
    'cpu_threads':1,'worker_threads':1,'max_ram_gib':.5,'timeout_seconds':120,'environment':{},'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,
    'decision':'Extract existing collective scalar arguments before spending GPUs on frozen-weight or readiness changes; distinguish RS/AG logical sizes while retaining absent metadata and NCCL waiting unknowns.',
    'hold_reason':'Root admission and one earned rank0 v4 result/job/receipt/AP byte binding required; no new GPU operation.',
    'source_sha256':{**source,str(prep_path):sha(prep_path)}}
mf_path=HERE/(STEM+'manifest-v1.json');write(mf_path,mf)
ready=HERE/(STEM+'ready-v1.json');write(ready,{'status':'HELD_ONE_TRACE_COLLECTIVE_METADATA_READY','preparation':{'path':str(prep_path),'sha256':sha(prep_path)},
    'manifest':{'path':str(mf_path),'sha256':sha(mf_path)},'reader':prep['reader'],'proof':{'path':str(proof),'sha256':sha(proof)},'resources':prep['resources'],
    'root_binding':'Copy prep flags admitted; actual={result,job,receipt,producer_AP}, each {path,sha256}, using source-bound actual rank0 v4 output/job/receipt/AP. Add root_source_admission={path,sha256}. AP sources=prep sources+prep pin+review pin+four actual pins; MF=AP sources+AP pin, admittedflags. No trace pin guessed: runtime requires sha(trace)==earned scalar trace_SHA.',
    'CPU':{'seconds':time.monotonic()-started,'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}})
print(json.dumps({'ready':str(ready),'SHA':sha(ready),'prep_SHA':sha(prep_path),'reader_SHA':sha(reader),'manifest_SHA':sha(mf_path)}))
