"""Same original image alias and accepted byte identity; no task-specific grading rule."""
import json
from pathlib import Path
import subprocess

from e2b_next_TRAIN17_group_resume_20261008_v3 import require, sha
import e2b_summary_visible_projection_resume_20261008 as projection

ROOT = Path(__file__).resolve().parents[3]
ALIAS = 'gemma-swe-sandbox:public'
CONTRACT = 'TRAIN17_original_image_alias_exact_digest_v1'
IDENTITY = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v3/worker/cycle/attempt0/Docker-image-alias-gate.json'
IDENTITY_SHA = '38049a31d2e99e191c943960cff3f4b7a0712f7a6726e359466c8e73e0054258'


def image_gate(command=None):
    require(sha(IDENTITY) == IDENTITY_SHA, 'Accepted original image byte identity changed')
    original = json.loads(IDENTITY.read_text())
    require(original['image_alias'] == ALIAS and original['exit_code'] == 0 and original['image_modified'] is False, 'Original image alias identity is incomplete')
    argv = ['docker', 'image', 'inspect', ALIAS, '--format', '{{.Id}}']
    result = subprocess.run(argv, text=True, capture_output=True, timeout=5) if command is None else command(argv, timeout=5)
    require(result.returncode == 0 and result.stdout.strip() == original['actual_image_id'], 'Original alias no longer names accepted image bytes')
    return {'schema': CONTRACT, 'image_alias': ALIAS, 'actual_image_id': result.stdout.strip(),
        'image_identity': {'path': str(IDENTITY), 'sha256': IDENTITY_SHA}, 'argv': argv,
        'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
        'source': {'path': str(Path(__file__)), 'sha256': sha(__file__)}, 'image_modified': False}


def bind_runner(runner):
    projection.bind_runner(runner)
    require(runner.IMAGE == ALIAS, 'Unchanged cleanup validator requires original sandbox alias')
    runner._TRAIN17_IMAGE_ALIAS_EVIDENCE = image_gate(runner.command)


def qualified_evidence(record):
    path = Path(record['environment_reset_id'])/'Docker-image-alias-gate.json'
    require(record['direct_source_sha256'].get(str(path)) == sha(path), 'Actual image evidence is not episode source-bound')
    value = json.loads(path.read_text()); original = json.loads(IDENTITY.read_text())
    require(sha(IDENTITY) == IDENTITY_SHA and value['schema'] == CONTRACT and value['image_alias'] == ALIAS
        and value['actual_image_id'] == original['actual_image_id']
        and value['image_identity'] == {'path': str(IDENTITY), 'sha256': IDENTITY_SHA}
        and value['argv'] == ['docker', 'image', 'inspect', ALIAS, '--format', '{{.Id}}']
        and value['exit_code'] == 0 and value['stdout'].strip() == value['actual_image_id']
        and value['source'] == {'path': str(Path(__file__)), 'sha256': sha(__file__)} and value['image_modified'] is False,
        'Actual original alias/digest evidence differs')
    return value
