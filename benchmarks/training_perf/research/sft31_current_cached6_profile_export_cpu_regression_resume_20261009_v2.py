"""Actual compiled exporter regression using a tiny fake profiler; no framework."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import tempfile
import time
from types import SimpleNamespace

import sft31_current_cached6_profile_resume_20261009_v1 as old
import sft31_current_cached6_profile_resume_20261009_v2 as fixed

def pin(path):
    p=Path(path);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

class FakeProfiler:
    def __init__(self):self.calls=0
    def export_chrome_trace(self,path):
        self.calls+=1;Path(path).write_text('{"traceEvents":[]}\n')

def registry():
    owner=SimpleNamespace(call=lambda x:x);original=owner.call;owner.call=lambda x:None
    return dict(originals=[(owner,'call',original)],module_calls=[],module_properties=[],restored=False,
                clock_anchors=dict(before_profile={'fixture':True},after_profile={'fixture':True})),owner,original

def main():
    assert sorted(os.sched_getaffinity(0))==[44]
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(30);began=time.monotonic()
    assert pin(old.ENTRY)['sha256']=='5e6b3ad8392a6729ab37c6ac1644595a1309663d42327abfe455b6c4fb242674'
    # Bind only this fake export to the actual retained v1 plan; no v2 admission or run.
    fixed.AP=old.AP
    old_export=old.helpers()['export'];new_export=fixed.helpers()['export'];assert new_export.__globals__['json'] is json
    with tempfile.TemporaryDirectory(prefix='sft31-export-cpu-') as directory:
        root=Path(directory);failed=root/'failed';passed=root/'passed';failed.mkdir();passed.mkdir()
        r,o,f=registry();p=FakeProfiler()
        try:old_export(p,r,failed,4)
        except NameError as e:assert str(e)=="name 'json' is not defined"
        else:raise AssertionError('Original failure not reproduced')
        assert p.calls==1 and (failed/'rank4.trace.json').exists() and not (failed/'rank4.critical-modules.json').exists() and r['restored'] and o.call is f
        r,o,f=registry();p=FakeProfiler();new_export(p,r,passed,4);value=json.loads((passed/'rank4.critical-modules.json').read_text())
        assert p.calls==1 and value['profile_update']==6 and value['rank']==4 and value['trace_bytes']==(passed/'rank4.trace.json').stat().st_size
        assert value['original_methods_restored'] and r['restored'] and o.call is f and value['clock_anchors']==r['clock_anchors']
        assert value['tensor_values_captured']==value['tensor_references_retained']==0 and value['new_CUDA_synchronization_calls']==0 and not value['prefetch_policy_modified']
        actual=old.read(old.HERE/'../../results/training_perf/gpu_queue/jobs/sft31_current_cached6_update6_profile_resume_20261009_v1/worker/candidate/packed-retention-rank4.json')
        assert value['executed_source_fork_sha256']==actual['executed_SFT_source_sha256']
        try:new_export(p,r,passed,4)
        except ValueError as e:assert str(e)=='Append-only original trace'
        else:raise AssertionError('Duplicate export was not rejected')
        assert p.calls==1
        forward=old.ENTRY.read_text().replace('import inspect\n','import inspect\nimport json\n',1).replace("(STEM+'preparation-v1.json')","(STEM+'preparation-v2.json')",1).replace("(STEM+'admitted-plan-v1.json')","(STEM+'admitted-plan-v2.json')",1).replace("LABEL='sft31_current_cached6_update6_profile_resume_20261009_v1'","LABEL='sft31_current_cached6_update6_profile_resume_20261009_v2'",1).replace('scope=dict(require=require,hashlib=hashlib,Path=Path,time=time,os=os,contextmanager=contextmanager,','scope=dict(require=require,hashlib=hashlib,Path=Path,time=time,os=os,json=json,contextmanager=contextmanager,',1)
        assert forward==fixed.ENTRY.read_text();ast.parse(forward)
        result=dict(schema='sft31_actual_export_fake_profiler_cpu_regression_v2',status='PASS',checks=['Original actual helper reproduces NameError after raw trace and before companion','Fixed actual helper exports scalar companion and original current executed-source hash','Original observed methods restored before both failed and successful exports','Actual duplicate trace export rejected before fake profiler second call','Minimal v2 source changes exactly json import/namespace plus distinct held plan/label paths'],sources=[pin(old.ENTRY),pin(fixed.ENTRY),pin(__file__)],executed_SFT_source_sha256=value['executed_source_fork_sha256'],resources=dict(CPU_affinity=[44],math_threads=1,AS_limit_bytes=2**30,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_GPU_model_archive_calls=0),scope='Tiny fixture-only actual exporter call. No original artifact edited, no fresh trajectory/profile/quality qualification and no v2 dispatch admission.',default_off=True,dispatch_allowed=False)
    output=old.HERE/'sft31-current-cached6-profile-retained-resume-20261009-export-regression-v2.json'
    with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result));signal.alarm(0)

if __name__=='__main__':main()
