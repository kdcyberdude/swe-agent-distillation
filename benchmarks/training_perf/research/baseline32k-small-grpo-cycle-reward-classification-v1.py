"""Classify one proved candidate SyntaxError using the unchanged original grader.

CPU metadata only. Exit 2 is accepted only for the exact TRAIN31 task, pinned
passing reference/image control, changed non-test source, and matching AST/log.
Unknown interruption, internal error, timeout and memory failures stay ungraded.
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
CONTROL = ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task31-grader-v2/result.json'
CONTROL_SHA = '35a09031c1519cfb1f01ee5b0e0c88d139fb1784f39afdf35630a32243078d2a'
ORIGINAL_HEAD = '8704f8553a3721c8d1bb7f2a1c82b93212d2d429'
PROOF = 'candidate-error-proof.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_candidate(*, workspace, run_dir, runner, original_head):
    workspace, run_dir = Path(workspace).resolve(), Path(run_dir).resolve()
    require(Path(runner.__file__).resolve() == RUNNER and sha(RUNNER) == RUNNER_SHA,
            'Unchanged original grader source required')
    require(original_head == ORIGINAL_HEAD, 'Exact pre-actor published reset HEAD required')
    log_path, patch_path = run_dir/'verification_pytest.log', run_dir/'agent.patch'
    log, patch = log_path.read_text(), patch_path.read_text()
    require(re.search(r'Interrupted: 1 error during collection', log)
            and re.search(r'\n1 error in [0-9.]+s\s*\Z', log)
            and not re.search(r'INTERNALERROR|KeyboardInterrupt|MemoryError|OutOfMemory|Killed', log),
            'Only one proved source collection error may qualify')
    matches = re.findall(r'File "/workspace/([^"\n]+)", line (\d+)', log)
    require(len(matches) == 1 and len(re.findall(r'SyntaxError:', log)) == 1,
            'One exact source SyntaxError location required')
    relative, line = matches[0]
    path = Path(relative)
    require(not path.is_absolute() and '..' not in path.parts and path.suffix == '.py'
            and not any(part.lower() in ('test', 'tests') for part in path.parts)
            and not path.name.startswith('test_') and path.name != 'conftest.py',
            'Changed non-test Python source required')
    candidate = workspace/path
    require(candidate.resolve().is_relative_to(workspace) and not candidate.is_symlink(),
            'Candidate source must remain in the acting workspace')

    def git(*args):
        result = runner.command(['git', *args], cwd=workspace, timeout=5)
        require(result.returncode == 0, 'Read-only Git evidence failed')
        return result.stdout

    require(git('diff', 'HEAD', '--binary') == patch, 'Retained patch differs from actual candidate')
    changed = git('diff', '--name-only', '-z', 'HEAD').rstrip('\0').split('\0')
    require(relative in changed, 'SyntaxError source is absent from the generated patch')
    original = git('show', original_head+':'+relative)
    require(git('show', 'HEAD:'+relative) == original, 'Agent changed the reference HEAD source')
    ast.parse(original, filename=relative)
    text = candidate.read_text()
    try:
        ast.parse(text, filename=relative)
    except SyntaxError as error:
        require(error.lineno == int(line) and error.text and error.text.strip() in log
                and re.search(r'SyntaxError:\s*'+re.escape(error.msg)+r'\s*(?:\n|\Z)', log),
                'Candidate AST error must match the actual grader file, line and message')
        syntax = {'type': 'SyntaxError', 'line': error.lineno, 'offset': error.offset,
                  'message': error.msg, 'source_line': error.text.strip()}
    else:
        raise ValueError('Candidate source parses; collection failure remains ungraded')
    return {'source_file': relative, 'candidate_AST': syntax, 'original_source_parses': True,
            'original_published_HEAD': original_head, 'actual_workspace_HEAD': git('rev-parse', 'HEAD').strip(),
            'original_file_sha256': hashlib.sha256(original.encode()).hexdigest(),
            'actual_patch_matches_retained': True,
            'direct_source_sha256': {str(p): sha(p) for p in (candidate, log_path, patch_path, RUNNER)}}


def classify(*, verification, workspace, run_dir, runner, original_head, proof_path=None):
    if (verification.get('failure_stage') != 'pytest' or verification.get('resolved') is not False
            or type(verification.get('pytest_exit_code')) is not int or verification['pytest_exit_code'] != 2):
        return False
    require(sha(CONTROL) == CONTROL_SHA, 'Earned original grader reference control changed')
    control = json.loads(CONTROL.read_text())
    image_path = Path(run_dir)/'Docker-image-alias-gate.json'
    image = json.loads(image_path.read_text())
    require(control['passed'] is True and control['task_id'] == 'fastapi_9425'
            and control['task_number'] == 31 and control['results']['reference']['resolved'] is True
            and control['results']['reference']['pytest_exit_code'] == 0
            and control['original_grader_source_sha256'] == RUNNER_SHA
            and control['original_grading_semantics_unchanged'] is True
            and image['image_alias'] == control['image_alias']
            and image['actual_image_id'] == control['actual_image_id']
            and image['exit_code'] == 0 and image['image_modified'] is False
            and verification['test_targets'] == control['results']['reference']['test_targets']
            and verification['excluded_tests'] == control['results']['reference']['excluded_tests'],
            'Same task/tests and unchanged image require a pinned passing original reference control')
    proof = inspect_candidate(workspace=workspace, run_dir=run_dir, runner=runner, original_head=original_head)
    proof.update(schema='baseline32k_small_GRPO_candidate_SyntaxError_reward_classification_v1',
                 verification=verification, actual_original_resolved=False, training_reward=0.0,
                 scope='Unchanged verifier result; narrow diagnostic classification of candidate source failure only.')
    proof['direct_source_sha256'].update({str(p): sha(p) for p in (Path(__file__).resolve(), CONTROL, image_path)})
    with (Path(run_dir)/PROOF if proof_path is None else Path(proof_path)).open('x') as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return True


def source_links(run_dir):
    links = {str(p): sha(p) for p in (Path(__file__).resolve(), CONTROL)}
    path = Path(run_dir)/PROOF
    if path.exists():
        proof = json.loads(path.read_text())
        for source, digest in proof['direct_source_sha256'].items():
            require(sha(source) == digest, 'Candidate-error evidence changed before episode closure')
            links[source] = digest
        links[str(path)] = sha(path)
    return links


def episode_source(code):
    helper = "__import__('importlib').import_module('baseline32k-small-grpo-cycle-reward-classification-v1')"
    before = "        require(verification.get('pytest_exit_code') == 1, 'Pytest interruption/internal error is not a training reward')"
    after = "        require(verification.get('pytest_exit_code') == 1 or "+helper+".classify(verification=verification, workspace=workspace, run_dir=run_dir, runner=runner, original_head=head.stdout.strip()), 'Pytest interruption/internal error is not a training reward')"
    require(code.count(before) == 1 and code.count('    for call in density:\n') == 1,
            'Original private reward/source-binding seams changed')
    code = code.replace(before, after, 1).replace('    for call in density:\n',
        '    links.update('+helper+'.source_links(run_dir))\n    for call in density:\n', 1)
    ast.parse(code)
    return code


if __name__ == '__main__':
    print(json.dumps({'default_off': True, 'GPU_Docker_calls': 0, 'reward_assigned': False}))
