"""Small synthetic trace/guard proof; no actual trace or framework read."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import e2b_decode_profile_exploratory_readout_resume_20261008 as reader


def main():
    began=time.monotonic();checks=[]
    def check(value,name):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(call,name):
        try:call()
        except ValueError:checks.append(name)
        else:raise AssertionError(name)
    base={'deviceProperties':[{'computeMajor':12,'computeMinor':0}], 'traceEvents':[
        {'cat':'cpu_op','ph':'X','pid':123,'tid':1,'name':'aten::mm','ts':1,'dur':4,'args':{'Input Dims':[[1,1536],[1536,6144]],'External id':7}},
        {'cat':'cuda_runtime','ph':'X','pid':123,'tid':1,'name':'cudaLaunchKernel','ts':2,'dur':1,'args':{'External id':7,'correlation':8}},
        {'cat':'kernel','ph':'X','pid':0,'tid':1,'name':'gemm','ts':5,'dur':2,'args':{'device':0,'External id':7,'correlation':8}},
        {'cat':'kernel','ph':'X','pid':0,'tid':1,'name':'gemm','ts':6,'dur':2,'args':{'device':0,'correlation':9}},
        {'cat':'user_annotation','ph':'X','pid':123,'tid':1,'name':'execute_context_0(0)_generation_1(1)','ts':1,'dur':10,'args':{}},
        {'cat':'gpu_memcpy','ph':'X','pid':0,'tid':1,'name':'Memcpy DtoH','ts':9,'dur':1,'args':{'bytes':1048576}}]}
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'small.pt.trace.json'
        def summarize(value=base,pid=123):path.write_text(json.dumps(value));return reader.summarize(path,pid)
        result=summarize()
        check(result['kernel_duration_sum_us']==4 and result['kernel_interval_union_us']==3,'raw summed/union durations independently recomputed')
        check(result['kernel_external_correlation_duration_us']==dict(unique=2,ambiguous=0,unmatched=2),'unique correlation and unmatched retained')
        check(result['matrix_CPU_Input_Dims'][0]['Input_Dims']==[[1,1536],[1536,6144]],'actual represented matrix dimensions retained')
        check(result['recorded_worker_execution_count']==1 and not result['observed_execution_count_matches_declared16'],'actual annotation count not fabricated16')
        check(result['observer_full_committed_q_qualified'] is result['M1_assumed'] is False,'trace does not confer density or assumed M1')
        check(result['copies_and_memsets'][0]['bytes_per_event']==1048576,'raw copy byte metadata retained')
        for field,value in [('computeMajor',8),('computeMinor',9)]:
            bad=json.loads(json.dumps(base));bad['deviceProperties'][0][field]=value
            rejects(lambda:summarize(bad),'reject different hardware '+field)
        rejects(lambda:summarize(base,124),'reject foreign actual worker PID')
        bad=json.loads(json.dumps(base));bad['traceEvents'][2]['args']['device']=1
        rejects(lambda:summarize(bad),'reject unleased visible GPU')
        bad=json.loads(json.dumps(base));bad['traceEvents'][3]['pid']=1
        rejects(lambda:summarize(bad),'reject multiple CUDA logical PIDs')
        bad=json.loads(json.dumps(base));bad['traceEvents'][0]['dur']=float('nan')
        rejects(lambda:summarize(bad),'reject nonfinite event duration')
        bad=json.loads(json.dumps(base));bad['traceEvents'][4]['pid']=9
        rejects(lambda:summarize(bad),'reject foreign iteration annotation')
        bad=json.loads(json.dumps(base));bad['traceEvents'].insert(1,{**bad['traceEvents'][0],'name':'aten::add','args':{'Input Dims':[[1,1536]],'External id':7}})
        result=summarize(bad)
        check(result['kernel_external_correlation_duration_us']['ambiguous']==2,'ambiguous external mapping retained unknown')
        path.write_text('{"deviceProperties": [], "traceEvents": [')
        rejects(lambda:reader.summarize(path,123),'reject malformed or incomplete trace')
    rejects(lambda:reader.analyze({'dispatch_admitted':False,'default_off':True}),'default-off fails before source/archive/trace I/O')
    check(reader.TRACE_CAP==128*2**20 and reader.OLD_CAP==64*2**20,'separate prospective exploratory cap preserves old cap')
    executed=subprocess.run([sys.executable,reader.__file__],capture_output=True,text=True,check=True)
    check(json.loads(executed.stdout)=={'status':'DEFAULT_OFF','GPU_calls':0},'CLI default-off has no GPU')
    check(not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton')),'no frameworks imported')
    source_sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    result={'schema':'e2b_decode_profile_exploratory_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'reader_sha256':source_sha(reader.__file__),'proof_source_sha256':source_sha(__file__),
        'CPU_resources':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'affinity':sorted(os.sched_getaffinity(0))},
        'actual_trace_payloads_read':False,'framework_imports':0,'GPU_calls':0,'original64MiB_gate_relaxed':False,
        'scope':'Small synthetic stream/dimension/correlation/PID/hardware/finite/admission guards only; no actual trace or sampler assessment.'}
    with (reader.HERE/'e2b-decode-profile-exploratory-readout-resume-20261008-CPU-proof-v1.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU_resources']['seconds']}))


if __name__=='__main__':main()
