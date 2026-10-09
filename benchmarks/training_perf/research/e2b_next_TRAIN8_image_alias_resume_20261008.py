"""Keep the original Docker recipe alias and require its qualified image bytes."""
import json
from pathlib import Path
import subprocess

import e2b_next_TRAIN8_syntax_grade_resume_20261008 as grade
from e2b_next_TRAIN8_group_resume_20261008 import require, sha

ALIAS = 'gemma-swe-sandbox:public'
CONTRACT = 'TRAIN8_original_image_alias_exact_baseline_digest_v3'


def image_gate(command=None):
    require(sha(grade.BASELINE) == grade.BASELINE_SHA, 'Qualified pristine image baseline changed')
    expected = json.loads(grade.BASELINE.read_text())['image_id']
    argv = ['docker', 'image', 'inspect', ALIAS, '--format', '{{.Id}}']
    if command is None:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=5)
    else:
        result = command(argv, timeout=5)
    require(result.returncode == 0 and result.stdout.strip() == expected,
        'Original sandbox image alias no longer names the qualified baseline bytes')
    return {'schema': CONTRACT, 'image_alias': ALIAS, 'actual_image_id': result.stdout.strip(),
        'baseline': {'path': str(grade.BASELINE), 'sha256': grade.BASELINE_SHA}, 'argv': argv,
        'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
        'source': {'path': str(Path(__file__)), 'sha256': sha(__file__)}, 'image_modified': False}


def bind_runner(runner):
    # This is the sole binding difference from v2; classification bodies stay original.
    grade.projection.bind_runner(runner)
    require(runner.IMAGE == ALIAS, 'Original sandbox image alias required by container_compliant')
    runner._TRAIN8_IMAGE_ALIAS_EVIDENCE = image_gate(runner.command)


def qualified_evidence(record):
    directory = Path(record['environment_reset_id'])
    path = directory/'Docker-image-alias-gate.json'
    require(record['direct_source_sha256'].get(str(path)) == sha(path), 'Actual alias evidence is not episode source-bound')
    value = json.loads(path.read_text())
    require(value['schema'] == CONTRACT and value['image_alias'] == ALIAS
        and value['actual_image_id'] == json.loads(grade.BASELINE.read_text())['image_id']
        and value['baseline'] == {'path': str(grade.BASELINE), 'sha256': grade.BASELINE_SHA}
        and value['argv'] == ['docker', 'image', 'inspect', ALIAS, '--format', '{{.Id}}']
        and value['exit_code'] == 0 and value['stdout'].strip() == value['actual_image_id']
        and value['source'] == {'path': str(Path(__file__)), 'sha256': sha(__file__)}
        and value['image_modified'] is False, 'Actual original alias/digest gate differs')
    return value
