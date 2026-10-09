"""Reuse original archive/resource/header admission tests with exact new output routes."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import tempfile
import textwrap
import time
import numpy as np
import e2b_query_tiled_attention_windowed_fp64_readout_resume_20261008 as r
from sft31_sdpa_fp64_reference_v1 import rounding

HERE=Path(__file__).resolve().parent

def run():
    began=time.monotonic();checks=[]
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Admission proof110s')))
    signal.setitimer(signal.ITIMER_REAL,110)
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:check(name,False)
    def write(path,value):path.write_text(json.dumps(value,allow_nan=False)+'\n')
    def link(path):return {'path':str(path),'sha256':r.sha(path)}
    old=HERE/'e2b_query_tiled_attention_readout_CPU_proof_resume_20261008.py'
    raw=old.read_text();fn=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    node=next(n for n in fn.body if isinstance(n,ast.With) and 'TemporaryDirectory' in ast.unparse(n))
    code=textwrap.dedent(ast.get_source_segment(raw,node))
    for before,after in [
        ("'e2b_query_tiled_attention_resume_20261008.py'","'e2b_query_tiled_attention_windowed_fp64_resume_20261008.py'"),
        ("'e2b_query_tiled_attention_operation_v1'","'e2b_query_tiled_attention_windowed_fp64_operation_v1'"),
        ("'worker/tiled-attention-operation.json'","'worker/windowed-fp64-tiled-attention-operation.json'")]:
        code=r.worker.replace(code,before,after)
    _,bits,_=rounding(np.ones((3,256),dtype=np.float64))
    exec(compile(code,__file__+':original-complete-synthetic-archive-resource-test','exec'),{**globals(),**locals()})
    check('No framework imported or actual GPU outputs read','torch' not in sys.modules)
    result={'schema':'e2b_windowed_fp64_archive_resource_CPU_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'reader_sha256':r.sha(r.__file__),'worker_sha256':r.sha(r.worker.__file__),'proof_source_sha256':r.sha(__file__),
        'original_proof_source':link(old),'executed_synthetic_source_sha256':hashlib.sha256(code.encode()).hexdigest(),
        'CPU':{'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
               'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_framework_calls':0,'math_threads':1}}
    assert result['CPU']['wall_seconds']<110 and result['CPU']['peak_RSS_bytes']<2*2**30
    signal.setitimer(signal.ITIMER_REAL,0);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=run()
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'checks':result['checks_count'],'CPU':result['CPU']}))
