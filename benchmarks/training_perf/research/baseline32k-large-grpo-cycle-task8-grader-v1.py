"""Bounded original task8 reference/baseline grader check, with no GPU work."""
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
    spec = importlib.util.spec_from_file_location('original_task8_grader',source)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    task = runner.load_task('requests_7505')
    assert task['base_commit']=='6f205ff422bccd5e4c4fc0b64c5f3e7df5181db6'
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
        for arm,patch in [('reference',task['patch']),('baseline','')]:
            directory = output/arm
            directory.mkdir()
            results[arm] = runner.verify(task,patch,directory)
            (output/'partial.json').write_text(json.dumps(results,indent=2)+'\n')
        assert results['reference']['resolved'] and results['reference']['pytest_exit_code']==0
        assert results['baseline']['failure_stage']=='pytest' and results['baseline']['pytest_exit_code']==1
        assert all(result['excluded_tests']==[] for result in results.values())
        report = dict(passed=True,task_number=8,task_id='requests_7505',image_alias=runner.IMAGE,
            actual_image_id=image.stdout.strip(),seconds=time.monotonic()-began,results=results,
            original_grader_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            CPU_affinity=[43],Docker_CPU_affinity=[43,44],Docker_RAM_GiB=8,worker_seconds=180,command_seconds=45,
            original_grading_semantics_unchanged=True,GPU_calls=0,new_actor_rollouts=0,
            scope='Original verifier test-patch/reference-fix pass and unchanged baseline failure. CPU/time controls only; reference fix never enters acting context. No training outcome, learner update or complete-cycle claim.')
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(passed=True,seconds=report['seconds'],image_id=report['actual_image_id'])))
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps(dict(passed=False,error=type(error).__name__+': '+str(error),results=results),indent=2)+'\n')
        raise
    finally:
        # Cleanup only this verifier's uniquely named container, even on timeout.
        subprocess.run(['docker','rm','-f',f'verify-{os.getpid()}-requests_7505'],capture_output=True,timeout=10)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.run:
        run(args.output)
    else:
        print('{"default_off":true,"GPU_Docker_calls":0}')
