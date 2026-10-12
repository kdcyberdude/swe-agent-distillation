"""Source/inverse and actual successor control-flow tests with fake Docker leaves."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = 'e2b-grpo-astra-original-cycle-independent-review-resume-20261011-'


def main():
    path = HERE/(P+'refcheck-v2.py')
    spec = importlib.util.spec_from_file_location('reviewed_refcheck_successor', path)
    candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)
    namespace = candidate.prepared()  # Whole wrapper source inverse checked here.
    parent_source = (HERE/'e2b_full_cycle_parent_v3.py').read_text()
    image = 'sha256:'+'c'*64
    original_run = subprocess.run
    cases = []
    with tempfile.TemporaryDirectory(dir=HERE, prefix=P+'owned-tests-') as tmp:
        directory = Path(tmp)
        for failed in (True, False):
            results = {}
            pytest_calls = []
            for label, code in [('reference',0),('baseline',1)]:
                arm = directory/f'grading-{failed}-{label}'; arm.mkdir()
                def start_workspace(task, work):
                    value = work/'workspace'; value.mkdir(parents=True); return value
                def command(args, **kwargs):
                    if args[:2] == ['docker','run']:
                        return SimpleNamespace(returncode=0,stdout='a'*64,stderr='')
                    if '/sandbox/setup.py' in args:
                        return SimpleNamespace(returncode=9 if failed else 0,stdout='',stderr='')
                    if 'pytest' in args:
                        pytest_calls.append(label)
                        return SimpleNamespace(returncode=code,stdout='',stderr='')
                    return SimpleNamespace(returncode=0,stdout='',stderr='')
                runner = SimpleNamespace(__file__=str(ROOT/'benchmarks/run_one.py'), Path=Path, os=os, shutil=shutil,
                    command=command,start_workspace=start_workspace,test_targets=lambda patch:['tests/test_dependency_yield_scope.py'],
                    ENVIRONMENT_EXCLUSIONS={},docker_args=lambda *a,**k:[],IMAGE='gemma-swe-sandbox:public',bootstrap=lambda *a,**k:None)
                candidate.install_runner(runner)  # Exact original runner inverse checked here.
                results[label] = runner.verify(dict(instance_id='fastapi_14301',repo='fastapi/fastapi',test_patch='',created_at='2025'),
                                               'patch' if label=='reference' else '', arm)
            if failed:
                assert not pytest_calls and all(r['failure_stage']=='postpatch_setup' and r['setup_exit_code']==9 for r in results.values())
                assert not namespace['outcomes'](results['reference'],results['baseline'])
            else:
                assert pytest_calls == ['reference','baseline'] and namespace['outcomes'](results['reference'],results['baseline'])
        cases.extend(['setup_failure_rejected_before_pytest','unchanged_reference0_baseline1_pass'])

        for mode in ('success','wrong_image','wrong_cpu','foreign','run_timeout','run_nonzero','inspect_error'):
            arm = directory/mode; arm.mkdir(); intents = arm/'container-receipts'
            helpers = candidate.helpers_for(namespace['docker_helpers'], parent_source, image)
            state = {'exists':False,'removed':False,'bootstrap':False}
            calls = []
            def fake(argv, *args, **kwargs):
                calls.append(list(argv))
                if list(argv[:2]) in (['docker','run'],['/usr/bin/docker','run']):
                    assert '--cpuset-cpus=40,41' in argv
                    state['exists'] = True
                    if mode == 'run_timeout': raise subprocess.TimeoutExpired(argv,1)
                    return SimpleNamespace(returncode=1 if mode=='run_nonzero' else 0,stdout='a'*64,stderr='failed')
                if argv[1:3] == ['container','inspect']:
                    if not state['exists']:
                        return SimpleNamespace(returncode=1,stdout='',stderr='No such container')
                    if mode=='inspect_error':
                        return SimpleNamespace(returncode=1,stdout='',stderr='daemon unavailable')
                    intent = json.loads((intents/'docker0.intent.json').read_text())
                    value = {'Id':'a'*64,'Name':'/'+intent['name'],'Image':image if mode!='wrong_image' else 'sha256:'+'d'*64,
                        'Config':{'Image':'gemma-swe-sandbox:public','Labels':{'codex.e2b_cycle_owner':'foreign' if mode=='foreign' else 'owned',
                            'codex.e2b_collector_pid':str(os.getpid())}},
                        'Mounts':[{'Source':intent['workspace'],'Destination':'/workspace'}],
                        'HostConfig':{'Memory':8*2**30,'NanoCpus':2*10**9,'PidsLimit':256,
                            'CpusetCpus':'12,13' if mode=='wrong_cpu' else '40,41','Privileged':False}}
                    return SimpleNamespace(returncode=0,stdout=json.dumps([value]),stderr='')
                if argv[1:3] == ['rm','-f']:
                    assert mode not in ('foreign','inspect_error') and argv[-1]=='a'*64
                    state.update(exists=False,removed=True)
                    return SimpleNamespace(returncode=0,stdout='',stderr='')
                raise AssertionError(argv)
            subprocess.run = fake
            raised = False
            try:
                try:
                    with helpers.collector_docker_receipts(intents,'owned',arm):
                        response = subprocess.run(['docker','run','--name',f'verify-{os.getpid()}-fastapi_14301',
                            '--mount',f'type=bind,src={arm}/verification/workspace,dst=/workspace',
                            '--memory=8g','--cpus=2','--pids-limit=256','gemma-swe-sandbox:public'],
                            capture_output=True,text=True,timeout=1)
                        if response.returncode: raise RuntimeError('original runner rejects nonzero Docker run')
                        state['bootstrap'] = True
                except (ValueError,RuntimeError,subprocess.TimeoutExpired):
                    raised = True
                finally:
                    try: helpers.cleanup_containers(intents,'owned',fake)
                    except ValueError:
                        assert mode in ('wrong_cpu','foreign','inspect_error')
                assert state['bootstrap'] == (mode=='success') and raised == (mode!='success')
                assert state['removed'] == (mode not in ('foreign','inspect_error'))
                assert subprocess.run is fake  # Context restored its exact inherited runner.
                if mode=='success':
                    started = json.loads((intents/'docker0.started.json').read_text())
                    assert started['resource_compliant'] and started['image_id']==image
                cases.append(mode)
            finally:
                subprocess.run = original_run
    result = dict(passed=True,cases=cases,scope='exact successor control-flow; declared fake process/Docker leaves',
        default_off=True,physical_CPU_pair=[40,41],concurrent_small_SFT_allowed=False,
        Docker_GPU_framework_snapshot_payload_actions=0,
        successor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        original_refcheck_sha256=candidate.ORIGINAL_SHA,original_runner_sha256=candidate.RUNNER_SHA,
        original_parent_sha256=candidate.PARENT_SHA,
        readiness_sha256=hashlib.sha256((HERE/'e2b-grpo-astra-original-cycle-resume-20261011-readiness-v2.json').read_bytes()).hexdigest())
    with (HERE/(P+'result-v2.json')).open('x') as stream: json.dump(result,stream,indent=2)
    print(json.dumps(result))


if __name__=='__main__': main()
