"""Bounded original task31 retained-candidate grader check, with no GPU work."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]


def run(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={43}
    source = ROOT/'benchmarks/run_one.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863'
    output = output.resolve()
    output.mkdir(exist_ok=False)
    deadline = time.monotonic()+180
    spec = importlib.util.spec_from_file_location('original_task31_grader',source)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    task = runner.load_task('fastapi_9425')
    assert task['base_commit']=='0bdc3ca3732e3742e094bea2b320e9774659ac38'
    os.environ['GRPO_LAB_BOUNDED_DOCKER']='1'
    original_command, original_args = runner.command,runner.docker_args
    def command(argv,*,cwd=None,timeout=None):
        remaining = max(1,deadline-time.monotonic())
        return original_command(argv,cwd=cwd,timeout=min(timeout or 45,45,remaining))
    def args(workspace,network='none'):
        return [*original_args(workspace,network=network),'--cpuset-cpus=43,44']
    runner.command,runner.docker_args = command,args
    image = command(['docker','image','inspect',runner.IMAGE,'--format','{{.Id}}'])
    assert image.returncode==0
    accepted = json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v3/worker/cycle/attempt0/Docker-image-alias-gate.json').read_text())
    assert image.stdout.strip()==accepted['actual_image_id']
    began = time.monotonic()
    results = {}
    try:
        patch_path = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN31-fullcycle-v3/worker/attempt1/agent.patch'
        patch = patch_path.read_text()
        assert hashlib.sha256(patch.encode()).hexdigest() == 'b168281086649bad5af9f54ee64f91fc39f5bab9e2ef7223dd45c7ade9b60e84'
        for arm,patch in [('candidate',patch)]:
            directory = output/arm
            directory.mkdir()
            results[arm] = runner.verify(task,patch,directory)
            (output/'partial.json').write_text(json.dumps(results,indent=2)+'\n')
        assert results['candidate']['resolved'] is False and results['candidate']['pytest_exit_code']==2
        assert results['candidate']['failure_stage']=='pytest'
        assert all(result['excluded_tests']==[] for result in results.values())
        report = dict(passed=True,task_number=31,task_id='fastapi_9425',image_alias=runner.IMAGE,
            actual_image_id=image.stdout.strip(),seconds=time.monotonic()-began,results=results,
            original_grader_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            CPU_affinity=[43],Docker_CPU_affinity=[43,44],Docker_RAM_GiB=8,worker_seconds=180,command_seconds=45,
            original_grading_semantics_unchanged=True,GPU_calls=0,new_actor_rollouts=0,
            retained_agent_patch_path=str(patch_path),retained_agent_patch_sha256=hashlib.sha256(patch_path.read_bytes()).hexdigest(),
            scope='Original benchmark verifier on the exact retained actual candidate. Its resolvedFalse/pytest2 outcome is recorded without re-running an actor. Not a completed GRPO episode, update or cycle.')
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(passed=True,seconds=report['seconds'],image_id=report['actual_image_id'])))
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps(dict(passed=False,error=type(error).__name__+': '+str(error),results=results),indent=2)+'\n')
        raise
    finally:
        # Cleanup only this verifier's uniquely named container, even on timeout.
        subprocess.run(['docker','rm','-f',f'verify-{os.getpid()}-fastapi_9425'],capture_output=True,timeout=10)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.run:
        run(args.output)
    else:
        print('{"default_off":true,"GPU_Docker_calls":0}')
