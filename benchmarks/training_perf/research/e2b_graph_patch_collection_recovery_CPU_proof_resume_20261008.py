"""Tiny offline recovery guards; no actual archived acting density assessed."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
WORKER = HERE/'e2b_graph_patch_collection_recovery_resume_20261008.py'


def run():
    began = time.monotonic()
    spec = importlib.util.spec_from_file_location('offline4_recovery_source', WORKER)
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    from e2b_offpolicy_admission_v1 import load
    basis = load(worker.BASIS, '_offline4_proof_original')
    checks = []
    def check(name, ok):
        assert ok, name
        checks.append({'name': name, 'passed': True})
    def reject(name, callback):
        try: callback()
        except (ValueError, KeyError, AssertionError): check(name, True)
        else: check(name, False)
    actual = {'policy': copy.deepcopy(worker.POLICY), 'dispatch_admitted': True,
              'default_off': False, 'worker_sha256': worker.sha(WORKER)}
    worker.admit(actual, {45}); check('explicit single-CPU defaultoff admission', True)
    for key, value in [('dispatch_admitted', False), ('default_off', True), ('worker_sha256', '0'*64)]:
        bad = copy.deepcopy(actual); bad[key] = value
        reject('reject admission '+key, lambda bad=bad: worker.admit(bad, {45}))
    reject('reject twoCPU', lambda: worker.admit(actual, {44,45}))
    bad = copy.deepcopy(actual); bad['policy']['max_output_tokens'] = 128
    reject('reject changed original output budget', lambda: worker.admit(bad, {45}))
    sources = {'same': 'a'}; worker.merge_sources(sources, {'same':'a','new':'b'})
    check('same source hashes merge', sources == {'same':'a','new':'b'})
    reject('conflicting original capture source hash', lambda: worker.merge_sources(sources, {'same':'b'}))
    original = __import__('inspect').getsource(basis.episode)
    changed = worker.episode_source(basis)
    before = "(grader.get('failure_stage') != 'pytest' or grader.get('pytest_exit_code') == 1)"
    after = "(grader.get('failure_stage') != 'pytest' or grader.get('pytest_exit_code') == 1 or _qualified_offline_patch(record, grader))"
    check('original source inverse bytes exact one qualifier seam', changed.replace(after,before) == original and changed.count(after) == 1)
    check('original source inverse AST exact', ast.dump(ast.parse(changed.replace(after,before))) == ast.dump(ast.parse(original)))
    identity = {'snapshot_sha256':'snapshot'}
    record = {'actor_identity':identity,'cycle_id':'cycle','attempt_index':4,'seed':731735,
        'task_id':'fastapi_14301','reset_observed':True,'tool_attempt':True,'environment_reset_id':'/fake/attempt4',
        'snapshot_sha256':'snapshot','direct_source_sha256':{},'rollout_id':'cycle-attempt4',
        'segments':[{'input_ids':[10,20],'old_logprobs':[None,-1.]}],
        'request_token_counts':[{'input_tokens':1,'output_tokens':1}],
        'density_calls':[{'engine_terminal_source':{'path':'/fake/terminal'},'sampler_source':{'path':'/fake/chat0.sampler.json'},
             'finish_reason':'length','request_seed':731735,'engine_request_id':'request'}],
        'verification':{'resolved':False,'failure_stage':'pytest','pytest_exit_code':2},'reward':0.,'reward_source':'grader:original'}
    packet = {'identity':identity,'cycle_id':'cycle','seeds':list(range(731731,731737)),'task_id':'fastapi_14301'}
    files = {'/fake/attempt4/training_calls.jsonl':'{}', '/fake/attempt4/density-calls.json':record['density_calls'],
        '/fake/attempt4/grader-result.json':record['verification'],
        '/fake/attempt4/environment-reset.json':{'snapshot_sha256':'snapshot','environment_reset_id':'/fake/attempt4'},
        '/fake/terminal':{},'/fake/chat0.http.json':{'HTTP_status':200,'request_utf8':'{}','response_utf8':'{}'},
        '/fake/chat0.tokenize.json':{'response_utf8':json.dumps({'tokens':[10]})}}
    class FakePath:
        def __init__(self,p): self.p=str(p)
        def __truediv__(self,p): return FakePath(self.p+'/'+p)
        def __str__(self): return self.p
        def resolve(self): return self
        def read_text(self): return files[self.p]
    calls = []
    core = SimpleNamespace(_private=lambda:SimpleNamespace(verify_density_source=lambda *a:None),
                            validate_observed_density=lambda **kw:calls.append(kw))
    namespace = {**vars(basis),'Path':FakePath,'read':lambda p:files[str(p)],'train_tasks':lambda:{'fastapi_14301'},
        'segments_from_calls':lambda *a,**kw:(record['segments'],record['request_token_counts']),
        '_qualified_offline_patch':lambda row,grader:row is record and grader == record['verification']}
    previous = sys.modules.get('e2b_chat_capture_v1')
    sys.modules['e2b_chat_capture_v1'] = SimpleNamespace(parse_chat=lambda *a:([10],[20],[-1.]))
    try:
        exec(compile(original,'original-episode','exec'),namespace)
        reject('original strict exit1-only qualifier remains failed',lambda:namespace['episode'](record,packet,core))
        exec(compile(changed,'offline4-episode','exec'),namespace)
        check('exact privately receipted false reward accepted',namespace['episode'](record,packet,core)['reward']==0.)
        check('original observed-density validator invoked same action coordinates',calls[-1]['returned_ids']==[20] and calls[-1]['old_logprobs']==[-1.])
        foreign=copy.deepcopy(record)
        reject('unreceipted copied record cannot use offline qualifier',lambda:namespace['episode'](foreign,packet,core))
        record['reward']=1.
        reject('canonical false reward cannot become true',lambda:namespace['episode'](record,packet,core)); record['reward']=0.
        files['/fake/chat0.http.json']['HTTP_status']=500
        reject('raw HTTP gate unchanged',lambda:namespace['episode'](record,packet,core)); files['/fake/chat0.http.json']['HTTP_status']=200
        files['/fake/chat0.tokenize.json']['response_utf8']='{"tokens":[11]}'
        reject('raw tokenize correspondence unchanged',lambda:namespace['episode'](record,packet,core))
    finally:
        if previous is None: sys.modules.pop('e2b_chat_capture_v1',None)
        else: sys.modules['e2b_chat_capture_v1']=previous
    check('missing reset evidence explicitly source-bound', 'source_bound_pre_acting_reset_guard' in WORKER.read_text()
          and 'Reset scalar was not serialized' in WORKER.read_text())
    check('episode duration explicit parent upperbound', 'complete_episode_seconds_is_original_parent_interval_upper_bound' in WORKER.read_text())
    check('original failed receipt retained/no original directory writes', "directory/'e2b-episode.json').exists()" in WORKER.read_text()
          and "output/'recovered-e2b-episode.json'" in WORKER.read_text())
    check('external duration unknown rather than inferred', "receipt['wall_seconds'] is None" in WORKER.read_text())
    check('exact resident function extracted without running worker', "node.name == 'resident_matches'" in WORKER.read_text())
    names = {'admitted_plan':HERE/'e2b-graph-cycle-resume-patch-collection-regrade-resume-20261008-admitted-plan-v3.json',
        'result':HERE/'e2b-graph-cycle-resume-patch-collection-regrade-resume-20261008-actual-v3/canonical-regrade-result.json',
        'CPU_receipt':HERE/'e2b-graph-cycle-resume-patch-collection-regrade-resume-20261008-external-CPU-receipt-v3.json'}
    links = {key:{'path':str(path),'sha256':worker.sha(path)} for key,path in names.items()}
    links['CPU_command'] = json.loads(names['CPU_receipt'].read_text())['command']
    newgrade = json.loads(names['result'].read_text())
    binding = {'canonical_regrade':links,'original_patch':newgrade['original_patch'],'old_pytest_log':newgrade['old_pytest_log']}
    check('new root-earned canonical metadata binding succeeds without actor raw data',worker.regrade(binding)[1]['resolved'] is False)
    original_pin = worker.pinned
    try:
        for key, value in [('exit_code',1),('wall_seconds',1.),('owned_container_cleanup_verified',False),('command',[])]:
            def altered(link, key=key, value=value):
                row=original_pin(link)
                if link==links['CPU_receipt']: row[key]=value
                return row
            worker.pinned=altered
            reject('reject root completion metadata '+key,lambda:worker.regrade(binding))
    finally:worker.pinned=original_pin
    reject('missing canonical receipt cannot recover',lambda:worker.regrade({'canonical_regrade':None}))
    proc = subprocess.run([sys.executable,str(WORKER)],capture_output=True,text=True,check=True,timeout=5,
                          env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    check('defaultoff performs zero framework/GPU/HTTP/Docker work', json.loads(proc.stdout)=={'dispatch_admitted':False,'framework_GPU_HTTP_Docker_calls':0})
    check('no framework modules imported', not any(name in sys.modules for name in ('torch','numpy','triton','transformers')))
    return {'schema':'e2b_archived_patch_collection_recovery_CPU_proof_v1','status':'PASS',
        'worker_sha256':worker.sha(WORKER),'proof_source_sha256':worker.sha(__file__),
        'checks':checks,'checks_count':len(checks),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'wall_seconds':time.monotonic()-began,'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'actual_attempt4_density_or_operand_errors_assessed':False,'GPU_HTTP_Docker_framework_model_calls':0,
        'scope':'Tiny fake episode/qualifier/source/defaultoff tests plus root-earned canonical metadata binding; no real archived raw4 data read or arithmetic changed.'}


if __name__ == '__main__': print(json.dumps(run(),indent=2,sort_keys=True))
