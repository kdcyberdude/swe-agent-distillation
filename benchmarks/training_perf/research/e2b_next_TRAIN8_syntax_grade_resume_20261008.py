"""Prospective narrow agent-source SyntaxError classification; no blanket exit mapping."""
import json
from pathlib import Path
import re
import sys

from e2b_next_TRAIN8_group_resume_20261008 import require, sha, TASK
import e2b_next_TRAIN8_episode_resume_20261008 as episode
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent
BASELINE = HERE/'e2b-next-TRAIN8-grader-cause-resume-20261008-v1.json'
BASELINE_SHA = 'aacc59477a456fd70d126d72c2d22be2ecfce248fb2cdecc3b57ae35c6630ab2'
CLEANUP = HERE/'e2b-next-TRAIN8-grader-cause-cleanup-resume-20261008-v1.json'
CLEANUP_SHA = '135a5979172ebd242fb3d505f6bafb65bb4bcc76730b4154e5df582581e52f3f'
CONTRACT = 'TRAIN8_pristine_baseline_and_agent_model_SyntaxError_v1'
MODEL_FILE = 'src/requests/models.py'


def baseline_gate():
    require(sha(BASELINE) == BASELINE_SHA and sha(CLEANUP) == CLEANUP_SHA, 'Pristine grader baseline evidence changed')
    baseline, cleanup = json.loads(BASELINE.read_text()), json.loads(CLEANUP.read_text())
    require(baseline['status'] == 'PRISTINE_COLLECTION_PASS_RETAINED_AGENT_PATCH_SYNTAX_FAILURE_REPRODUCED'
        and baseline['pristine_test_collection_exit'] == 0 and baseline['retained_patch_collection_exit'] == 4
        and baseline['retained_patch_compile_exit'] == 1 and baseline['owned_container_cleanup_exit'] == 0
        and cleanup['cause_evidence'] == {'path': str(BASELINE), 'sha256': BASELINE_SHA}
        and cleanup['temp_removed'] is True and cleanup['cleanup_exit'] == 0, 'Pristine/syntax/cleanup evidence is incomplete')
    for path in (episode.SOURCE.parents[3]/'benchmarks/run_one.py', episode.SOURCE.parents[3]/'data/sandbox/setup.py',
                 episode.SOURCE.parents[3]/'data/tasks.jsonl', episode.SOURCE.parents[3]/'data/snapshots/requests_7505.tgz'):
        require(sha(path) == baseline['sources'][str(path)], 'Original grader/bootstrap/task/snapshot source changed')
    return baseline


def bind_runner(runner):
    projection.bind_runner(runner)
    # Same qualified image bytes as the alias used in the actual causal baseline.
    runner.IMAGE = baseline_gate()['image_id']


def classify(verification, task, patch, run_dir, command):
    """Called only after the unchanged original binary grader has returned False."""
    if verification.get('failure_stage') != 'pytest' or verification.get('pytest_exit_code') != 4 or verification.get('resolved') is not False:
        return False
    baseline = baseline_gate()
    run_dir = Path(run_dir)
    if task['instance_id'] != TASK or task['base_commit'] != episode.BASE or task['repo'] != 'psf/requests':
        return False
    if re.findall(r'^diff --git (.+)$', patch, re.M) != [f'a/{MODEL_FILE} b/{MODEL_FILE}']:
        return False
    workspace = run_dir/'workspace'
    original = command(['git', 'show', 'HEAD:'+MODEL_FILE], cwd=workspace)
    actual_patch = command(['git', 'diff', 'HEAD', '--binary'], cwd=workspace)
    if original.returncode != 0 or actual_patch.returncode != 0 or actual_patch.stdout != patch:
        return False
    original_source = original.stdout
    source = (workspace/MODEL_FILE).read_text()
    if __import__('hashlib').sha256(original_source.encode()).hexdigest() != baseline['original_model_source_sha256']:
        return False
    try:
        compile(original_source, MODEL_FILE, 'exec')
    except SyntaxError:
        return False
    try:
        compile(source, MODEL_FILE, 'exec')
    except SyntaxError as error:
        if type(error) is not SyntaxError:
            return False
        details = {'type': type(error).__name__, 'line': error.lineno, 'offset': error.offset,
            'message': error.msg, 'source_line': source.splitlines()[error.lineno-1]}
    else:
        return False
    log_path = run_dir/'verification_pytest.log'
    log = log_path.read_text()
    if f'File "/workspace/{MODEL_FILE}", line {details["line"]}' not in log or 'SyntaxError: '+details['message'] not in log or details['source_line'].strip() not in log:
        return False
    path = run_dir/'agent-source-syntax-classification.json'
    value = {'schema': CONTRACT, 'task_id': TASK, 'base_commit': episode.BASE,
        'original_binary_grader_resolved': False, 'actual_pytest_exit_code': 4,
        'scope': 'Only agent.patch changing models.py, with pristine model SHA, successful qualified original test collection and the same source SyntaxError in actual grader output. Other pytest exits/errors remain rejected.',
        'baseline': {'path': str(BASELINE), 'sha256': BASELINE_SHA}, 'image_id': baseline['image_id'],
        'original_model_sha256': baseline['original_model_source_sha256'], 'patched_model': {'path': str(workspace/MODEL_FILE), 'sha256': sha(workspace/MODEL_FILE)},
        'agent_patch': {'path': str(run_dir/'agent.patch'), 'sha256': sha(run_dir/'agent.patch')},
        'actual_pytest_log': {'path': str(log_path), 'sha256': sha(log_path)}, 'SyntaxError': details,
        'classification_source': {'path': str(Path(__file__)), 'sha256': sha(__file__)}, 'compiler_version': sys.version}
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    verification['agent_source_syntax_classification'] = {'path': str(path), 'sha256': sha(path)}
    return True


def qualified_grade(grader, record):
    """Independent reader verifies the typed classification and every actual source link."""
    if grader.get('failure_stage') != 'pytest' or grader.get('pytest_exit_code') != 4 or grader.get('resolved') is not False:
        return False
    link = grader.get('agent_source_syntax_classification')
    if not link:
        return False
    directory = Path(record['environment_reset_id'])
    require(link['path'] == str(directory/'agent-source-syntax-classification.json') and sha(link['path']) == link['sha256'], 'Actual syntax classification path/hash differs')
    value = json.loads(Path(link['path']).read_text())
    baseline = baseline_gate()
    require(value['schema'] == CONTRACT and value['task_id'] == record['task_id'] == TASK and value['base_commit'] == episode.BASE
        and value['original_binary_grader_resolved'] is False and value['actual_pytest_exit_code'] == 4
        and value['baseline'] == {'path': str(BASELINE), 'sha256': BASELINE_SHA} and value['image_id'] == baseline['image_id']
        and value['original_model_sha256'] == baseline['original_model_source_sha256']
        and value['classification_source'] == {'path': str(Path(__file__)), 'sha256': sha(__file__)}, 'Actual source-proven syntax classification differs')
    for key, path in (('patched_model', directory/'workspace'/MODEL_FILE), ('agent_patch', directory/'agent.patch'), ('actual_pytest_log', directory/'verification_pytest.log')):
        require(value[key] == {'path': str(path), 'sha256': sha(path)}, 'Actual classified source artifact changed')
    patch = (directory/'agent.patch').read_text()
    require(re.findall(r'^diff --git (.+)$', patch, re.M) == [f'a/{MODEL_FILE} b/{MODEL_FILE}'], 'Classified patch changes a different source set')
    source = (directory/'workspace'/MODEL_FILE).read_text()
    try:
        compile(source, MODEL_FILE, 'exec')
    except SyntaxError as error:
        details = {'type': type(error).__name__, 'line': error.lineno, 'offset': error.offset,
            'message': error.msg, 'source_line': source.splitlines()[error.lineno-1]}
        require(type(error) is SyntaxError and details == value['SyntaxError'], 'Independently parsed actual syntax cause differs')
    else:
        raise ValueError('Actual classified source has no SyntaxError')
    log = (directory/'verification_pytest.log').read_text()
    require(f'File "/workspace/{MODEL_FILE}", line {details["line"]}' in log
        and 'SyntaxError: '+details['message'] in log and details['source_line'].strip() in log,
        'Actual pytest log does not contain the independently parsed agent source error')
    require(record['direct_source_sha256'].get(link['path']) == link['sha256'], 'Actual syntax witness not bound to episode sources')
    return True
