"""Exact retained TRAIN46 candidate error classification, after native verification.

No actor, framework or Docker calls. Unknown infrastructure failures stay ungraded.
"""
import ast
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNNER = ROOT/'benchmarks/run_one.py'
RUNNER_SHA = '83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863'
CONTROL = ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task46-grader-v1/result.json'
CONTROL_SHA = '1a901246c8f7e9affe5b442bbd124fb843f115d7cc1d730592cb6f76a22e9c9f'
SELECTION = HERE/'baseline32k-small-grpo-task46-selection-v1.json'
SELECTION_SHA = 'd46bed88da84413c78e5271b2f9311fe67d5756c10f4a4120f093194dd09a0cf'
ATTEMPT = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN46-fullcycle-v10/worker/attempt4'
PATCH_SHA = 'a8227366a2c22d83de752ab747c085bef66cfd58afc4e9c1394208b0267d0308'
HEAD = 'd75210450e09b460c76af3015e1680b485916264'
PARENT_HEAD = '9c4881dc9e15b24186eb7d542752e6c554156222'
RELATIVE = 'src/requests/utils.py'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    path = Path(path)
    require(path.stat().st_size <= 1024*1024, 'Only compact metadata/source may be read')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    sha(path)
    return json.loads(Path(path).read_text())


def error_matches(log, error):
    """Reject generic interruption/OOM; require the actual candidate AST location."""
    if re.search(r'INTERNALERROR|KeyboardInterrupt|MemoryError|OutOfMemory|Killed|Segmentation fault', log):
        return False
    locations = re.findall(r'File "/workspace/([^"\n]+)", line (\d+)', log)
    types = re.findall(r'\b(SyntaxError|IndentationError|TabError):', log)
    return (locations == [(RELATIVE, str(error.lineno))]
            and types == [type(error).__name__]
            and bool(error.text) and error.text.strip() in log
            and bool(re.search(re.escape(type(error).__name__)+r':\s*'
                               +re.escape(error.msg)+r'\s*(?:\n|\Z)', log)))


def classify(native_receipt, runner):
    receipt_path = Path(native_receipt).resolve()
    receipt = read_json(receipt_path)
    verification = receipt['verification']
    if (verification.get('resolved') is not False or verification.get('failure_stage') != 'pytest'
            or type(verification.get('pytest_exit_code')) is not int
            or verification['pytest_exit_code'] not in (2, 4)):
        return None
    require(Path(runner.__file__).resolve() == RUNNER and sha(RUNNER) == RUNNER_SHA,
            'Unchanged original verifier required')
    require(sha(CONTROL) == CONTROL_SHA and sha(SELECTION) == SELECTION_SHA,
            'Pinned passing reference/selection changed')
    control, selection = read_json(CONTROL), read_json(SELECTION)
    image = read_json(ATTEMPT/'Docker-image-alias-gate.json')
    reference = control['results']['reference']
    require(control['passed'] is True and control['task_number'] == 46
            and control['instance_id'] == selection['instance_id'] == 'requests_7309'
            and reference['resolved'] is True and reference['pytest_exit_code'] == 0
            and control['original_runner_sha256'] == RUNNER_SHA
            and control['original_semantics_unchanged'] is True
            and receipt['original_verify_unchanged'] is True
            and receipt['task_number'] == 46 and receipt['instance_id'] == 'requests_7309'
            and receipt['actual_image_id'] == control['actual_image_id'] == image['actual_image_id']
            and image['image_alias'] == receipt['image_alias'] == 'gemma-swe-sandbox:public'
            and image['exit_code'] == 0 and image['image_modified'] is False
            and verification['test_targets'] == reference['test_targets'] == ['tests/test_utils.py']
            and verification['excluded_tests'] == reference['excluded_tests'] == [],
            'Same native task, image and passing reference tests required')
    for path, digest in receipt['source_sha256'].items():
        require(sha(path) == digest, 'Native verification source changed')
    patch = ATTEMPT/'agent.patch'
    require(sha(patch) == receipt['retained_patch_sha256'] == PATCH_SHA,
            'Exact paid candidate patch required')
    workspace = ATTEMPT/'workspace'
    candidate = workspace/RELATIVE
    require(not candidate.is_symlink() and candidate.resolve().is_relative_to(workspace.resolve()),
            'Actual non-test candidate must remain in its retained workspace')

    def git(*args):
        result = runner.command(['git', *args], cwd=workspace, timeout=5)
        require(result.returncode == 0, 'Read-only native workspace Git evidence failed')
        return result.stdout

    require(git('rev-parse', 'HEAD').strip() == HEAD
            and git('rev-parse', 'HEAD^').strip() == PARENT_HEAD,
            'Actual bootstrap baseline and published reset parent required')
    require(git('diff', 'HEAD', '--binary') == patch.read_text()
            and git('diff', '--name-only', '-z', 'HEAD') == RELATIVE+'\0',
            'One exact changed non-test file required')
    original = git('show', 'HEAD:'+RELATIVE)
    require(original == git('show', PARENT_HEAD+':'+RELATIVE)
            and hashlib.sha256(original.encode()).hexdigest()
                == 'c433154e14f78de6d50ea7fe753825b8bbb3c9459468dee052f8b68edc2572dc',
            'Bootstrap baseline source must equal original published reset source')
    ast.parse(original, filename=RELATIVE)
    require(sha(candidate) == '3020bcf7ff08ff153f4d6fea247499d6be8bd639b2aba1a28432adf15f70d2c6',
            'Retained actual candidate source changed')
    native_log = receipt_path.parent/'candidate/verification_pytest.log'
    old_log = ATTEMPT/'verification_pytest.log'
    sha(native_log), sha(old_log)
    try:
        ast.parse(candidate.read_text(), filename=RELATIVE)
    except SyntaxError as error:
        require(error_matches(native_log.read_text(), error) and error_matches(old_log.read_text(), error),
                'Both actual original grader logs must match the candidate AST error')
        syntax = dict(type=type(error).__name__, line=error.lineno, offset=error.offset,
                      message=error.msg, source_line=error.text.strip())
    else:
        raise ValueError('Candidate parses; failed verification remains ungraded')
    paths = (RUNNER, CONTROL, SELECTION, Path(__file__).resolve(), patch, candidate,
             native_log, old_log, ATTEMPT/'Docker-image-alias-gate.json', receipt_path)
    return dict(schema='baseline32k_small_GRPO_task46_native_candidate_error_v1',
                actual_native_verification=verification, training_reward=0.0,
                candidate_AST=syntax, original_source_parses=True,
                actual_baseline_HEAD=HEAD, canonical_reset_parent_HEAD=PARENT_HEAD,
                baseline_source_equals_published_source=True,
                direct_source_sha256={str(path): sha(path) for path in paths},
                completed_episode=False, genuine_learner_updates=0, qualified_complete_cycle=False,
                scope='Native failed-solution result only. Existing actor trajectory/density identity '
                      'and completed prefix must be joined before episode recovery; no actor rerun.')


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"reward_assigned":false}')
