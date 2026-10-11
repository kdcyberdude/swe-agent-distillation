"""Default-off original verifier on the exact retained TRAIN46 attempt4 patch.

Root-only execution: CPU43, Docker43-44/4GiB, worker60s. No new actor/GPU work.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLASSIFIER = HERE/'baseline32k-small-grpo-task46-reward-classification-v1.py'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory_fd = os.open(Path(path).parent, os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def run(output):
    assert os.environ.get('BASELINE32K_TASK46_CANDIDATE_GRADER_ROOT_ADMITTED') == '1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43}
    classifier = load('task46_exact_candidate_classifier', CLASSIFIER)
    assert classifier.sha(classifier.RUNNER) == classifier.RUNNER_SHA
    assert classifier.sha(classifier.CONTROL) == classifier.CONTROL_SHA
    assert classifier.sha(classifier.SELECTION) == classifier.SELECTION_SHA
    assert classifier.sha(classifier.ATTEMPT/'agent.patch') == classifier.PATCH_SHA
    output = output.resolve()
    output.mkdir(exist_ok=False)
    began, deadline = time.monotonic(), time.monotonic()+55
    runner = load('unchanged_original_task46_grader', classifier.RUNNER)
    function = next(node for node in ast.parse(classifier.RUNNER.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'verify')
    verify_ast_sha = hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()
    original_verify = runner.verify
    selection = classifier.read_json(classifier.SELECTION)
    with (ROOT/'data/tasks.jsonl').open('rb') as stream:
        for number, line in enumerate(stream, 1):
            if number == selection['dataset_row']['line_number']:
                assert hashlib.sha256(line).hexdigest() == selection['dataset_row']['raw_line_sha256']
                break
        else:
            raise ValueError('Canonical selected task row missing')
    task = runner.load_task('requests_7309')
    assert task['base_commit'] == selection['dataset_row']['base_commit']
    assert task['repo'] == 'psf/requests' and task['created_at'] == '2026-03-30T15:27:35Z'
    os.environ['GRPO_LAB_BOUNDED_DOCKER'] = '1'
    original_command, original_args = runner.command, runner.docker_args

    def command(argv, *, cwd=None, timeout=None):
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Root-bounded native verifier deadline exceeded')
        return original_command(argv, cwd=cwd, timeout=min(timeout or 30, 30, remaining))

    def args(workspace, network='none'):
        return [('--memory=4g' if arg == '--memory=8g' else arg)
                for arg in original_args(workspace, network=network)]+['--cpuset-cpus=43,44']

    def expired(_signum, _frame):
        raise TimeoutError('Native verifier worker 55s deadline exceeded')

    runner.command, runner.docker_args = command, args
    previous_handler = signal.signal(signal.SIGALRM, expired)
    signal.alarm(55)
    verification = None
    try:
        image = command(['docker', 'image', 'inspect', runner.IMAGE, '--format', '{{.Id}}'])
        control = classifier.read_json(classifier.CONTROL)
        assert image.returncode == 0 and image.stdout.strip() == control['actual_image_id']
        candidate = output/'candidate'
        candidate.mkdir()
        patch = (classifier.ATTEMPT/'agent.patch').read_text()
        verification = original_verify(task, patch, candidate)
        assert runner.verify is original_verify
        sources = (classifier.RUNNER, CLASSIFIER, Path(__file__).resolve(), classifier.CONTROL,
                   classifier.SELECTION, classifier.ATTEMPT/'agent.patch')
        native = dict(schema='baseline32k_small_GRPO_task46_actual_original_verification_v1',
                      task_number=46, instance_id='requests_7309', verification=verification,
                      actual_image_id=image.stdout.strip(), image_alias=runner.IMAGE,
                      original_verify_unchanged=True, original_verify_AST_sha256=verify_ast_sha,
                      source_sha256={str(path): classifier.sha(path) for path in sources},
                      retained_patch_sha256=classifier.PATCH_SHA,
                      CPU_affinity=[43], Docker_CPU_affinity=[43, 44], Docker_RAM_GiB=4,
                      worker_seconds=60, inner_deadline_seconds=55, command_seconds=30,
                      elapsed_seconds=time.monotonic()-began,
                      resource_delta='Docker RAM4GiB vs passing original reference control8GiB; '
                                     'original grading function/tests/patch/network behavior unchanged',
                      GPU_framework_calls=0, actor_rollouts=0, training_reward=None,
                      scope='Durable actual original verifier return BEFORE candidate classification. '
                            'Not a recovered episode, learner update or complete cycle.')
        receipt_path = output/'native-verification.json'
        write(receipt_path, native)
        proof = classifier.classify(receipt_path, runner)
        if proof is not None:
            write(output/'candidate-error-proof.json', proof)
        report = dict(passed=True, results={'candidate': verification},
                      candidate_error_classified=proof is not None,
                      native_verification_ref=str(receipt_path),
                      native_verification_sha256=classifier.sha(receipt_path),
                      training_reward=None if proof is None else proof['training_reward'],
                      seconds=time.monotonic()-began, new_actor_rollouts=0, GPU_calls=0,
                      completed_episode=False, qualified_complete_cycle=False)
        write(output/'result.json', report)
        print(json.dumps(dict(passed=True, verification=verification,
                             candidate_error_classified=proof is not None, seconds=report['seconds'])))
    except BaseException as error:
        write(output/'failure.json', dict(passed=False, error=type(error).__name__+': '+str(error),
                                         actual_verification=verification,
                                         native_receipt_retained=(output/'native-verification.json').exists(),
                                         elapsed_seconds=time.monotonic()-began))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        subprocess.run(['docker', 'rm', '-f', f'verify-{os.getpid()}-requests_7309'],
                       capture_output=True, timeout=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    options = parser.parse_args()
    if options.run:
        assert options.output is not None
        run(options.output)
    else:
        print('{"default_off":true,"GPU_Docker_framework_calls":0}')
