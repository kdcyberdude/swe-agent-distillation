"""Tiny source/inverse/ownership/report fixtures; never launches nsys or systemd."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def load(stem):
    spec=importlib.util.spec_from_file_location(stem,HERE/(stem+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));started=time.perf_counter();checks={}
    capability=load('grpo31_v5_native_trace_runtime_admission_capability_resume_20261009_v1')
    selection=load('grpo31_v5_native_trace_runtime_admission_selection_resume_20261009_v1')
    http=ROOT/'grpo_workstation_lab/adapters/real5_capture_runner_v2.py'
    serving=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py'
    overlay=HERE/'grpo31_v5_native_trace_overlay_resume_20261009_v2.py'
    for source,route,key in [(http,selection.http_tree,'whole_classified_HTTP_source_inverse'),
        (serving,selection.serving_tree,'whole_rendered_native_source_inverse'),
        (overlay,selection.registered_overlay_tree,'whole_v2_source_inverse_after_ID_guard')]:
        routed=route(ast.parse(source.read_text()));compile(routed,str(source),'exec');checks[key]=True
    body=b'{"model":"original-model","max_tokens":2048,"stream":false,"n":1}'
    authority=dict(actor_id='actual-actor',invocation_id='a'*32,model='original-model',acting_base_url='http://127.0.0.1:8081/v1',original_HTTP_producer_sha256='b'*64)
    row=dict(request_kind='agent',request_body_sha256=hashlib.sha256(body).hexdigest(),proxy_upstream_endpoint=authority['acting_base_url'],ordinal=0,pid=123)
    marker=selection.phase_marker(row,body,authority)
    ids=[7,9,13];joined=selection.rendered_selection(marker,body,ids,'chatcmpl-original',authority,1)
    checks['phase_body_rendered_ids_exact_join']=joined['prompt_sha256']==hashlib.sha256(b'[7,9,13]').hexdigest() and joined['prompt_token_count']==3
    checks['SUMMARY_not_selected']=selection.phase_marker(dict(row,request_kind='frozen_compactor'),body,authority) is None
    checks['native_random_suffix_join']=selection.native_request_matches(joined,'chatcmpl-original-0123abcd')
    checks['wrong_native_ID_not_selected']=not any(selection.native_request_matches(joined,x) for x in ['chatcmpl-foreign-0123abcd','chatcmpl-original','chatcmpl-original-0123abcde','chatcmpl-original-0123ABCd'])
    rejected=0
    for altered,raw,tokens,ctx,count in [(dict(marker,invocation_id='c'*32),body,ids,authority,1),
        (marker,body+b' ',ids,authority,1),(marker,body,[True],authority,1),
        (marker,body,ids,authority,2),(marker,body,[],authority,1)]:
        try:selection.rendered_selection(altered,raw,tokens,'chatcmpl-original',ctx,count)
        except ValueError:rejected+=1
    checks['five_changed_body_epoch_prompt_contracts_rejected']=rejected==5
    inherited=capability.inherited_parent();unit='grpo-lab-grpo31tracecpuabcdef0123-range64.service';cmd=['exact','nsys','argv']
    class FakeOps:
        def __init__(self):self.properties=dict(ActiveState='active',InvocationID='d'*32,MainPID='1234',ControlGroup='/user.slice/'+unit);self.argv=cmd;self.tick=999
        def show(self,*args):return self.properties
        def cmdline(self,*args):return self.argv
        def start_ticks(self,*args):return self.tick
    original=inherited['identity'](FakeOps(),unit,[cmd],invocation='d'*32)
    checks['unchanged_original_parent_identity']=original['main_pid']==1234 and original['main_start_ticks']==999
    rejected=0
    for changed in ['argv','tick','invocation','cgroup','pid']:
        fake=FakeOps()
        if changed=='argv':fake.argv=['different']
        elif changed=='tick':fake.tick=None
        elif changed=='invocation':fake.properties['InvocationID']='e'*32
        elif changed=='cgroup':fake.properties['ControlGroup']='/other-unit'
        else:fake.properties['MainPID']='0'
        try:inherited['identity'](fake,unit,[cmd],invocation='d'*32)
        except RuntimeError:rejected+=1
    checks['five_ownership_changes_rejected']=rejected==5
    with tempfile.TemporaryDirectory(prefix='grpo31_trace_runtime_CPU_') as temporary:
        directory=Path(temporary)
        def database(name,starts,after=False):
            path=directory/(name+'.sqlite')
            with sqlite3.connect(path) as db:
                db.executescript('CREATE TABLE StringIds(id INTEGER,value TEXT);CREATE TABLE NVTX_EVENTS(textId INTEGER,text TEXT,start INTEGER);INSERT INTO StringIds VALUES(1,"CAPABILITY_ACTION"),(2,"CAPABILITY_AFTER_STOP");')
                db.executemany('INSERT INTO NVTX_EVENTS VALUES(1,NULL,?)',[(int(x*1e9),) for x in starts])
                if after:db.execute('INSERT INTO NVTX_EVENTS VALUES(2,NULL,32000000000)')
            return path
        checks['range64_report_fixture']=capability.report(database('range64',[i*.001 for i in range(64)]),'range64')['action_events']==64
        checks['duration30_report_fixture']=capability.report(database('duration30',[i*.1 for i in range(300)]),'duration30')['recorded_action_span_seconds']>29
        rejected=0
        for name,starts,after,mode in [('after',[0,.1],True,'range64'),('short',[0,1],False,'duration30'),('empty',[],False,'range64')]:
            try:capability.report(database(name,starts,after),mode)
            except ValueError:rejected+=1
        checks['post_stop_marker_short_duration_and_empty_report_rejected']=rejected==3
    default=subprocess.run([sys.executable,str(capability.SELF)],capture_output=True,text=True,timeout=5)
    checks['default_off_no_service_or_profiler_launch']=default.returncode==0 and json.loads(default.stdout)==dict(status='DEFAULT_OFF',profiler_launches=0,service_launches=0)
    checks['no_framework_NVTX_or_profiler_import']=not any(name in sys.modules for name in ['torch','vllm','nvtx','numpy'])
    sources=[Path(capability.__file__),Path(selection.__file__),Path(__file__),capability.PARENT,capability.LEASE,http,serving,overlay,
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/serve/engine/serving.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/engine/input_processor.py',
        ROOT/'benchmarks/telemetry_proxy.py',ROOT/'grpo_workstation_lab/adapters/fresh_grounded_K6_capture_runner_v1.py',
        Path('/usr/local/cuda-13/bin/nsys'),Path('/opt/nvidia/nsight-systems/2025.6.3/target-linux-x64/reports/nvtx_sum.py'),
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/nvtx/nvtx.py']
    pins={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    result=dict(schema='grpo31_v5_native_trace_runtime_admission_CPU_sourceproof_v1',status='PASS_CPU_SOURCE_AND_FIXTURES' if all(checks.values()) else 'FAIL_RETAINED',checks=checks,
        source_sha256=pins,scope='Pure source transforms, unchanged generic parent helpers and synthetic SQLite/body/ID fixtures. No actual profiler/systemd service, framework/NVTX import, native payload hash, model or episode.',
        actual_capability_verified=False,actual_GPU_actor_trace_admitted=False,
        resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),AS_limit_bytes=2**30,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,wall_seconds=time.perf_counter()-started,GPU_calls=0,actual_profiler_launches=0))
    path=HERE/'grpo31_v5_native_trace_runtime_admission_CPU_proof_resume_20261009_result_v1.json'
    with path.open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(dict(status=result['status'],checks=checks,result=str(path),seconds=result['resources']['wall_seconds'])))
    if not all(checks.values()):raise SystemExit(1)


if __name__=='__main__':main()
