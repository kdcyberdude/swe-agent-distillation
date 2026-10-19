"""Bind the admitted input-only snapshot cache before the unchanged seeded runner."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

from inference_adk_setup_profile import sha


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.spec.read_text())
    cache = spec['snapshot_cache']
    manifest = Path(cache['directory']) / 'manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == cache['manifest_sha256']
    admission = Path(cache['admission'])
    assert hashlib.sha256(admission.read_bytes()).hexdigest() == cache['admission_sha256']
    checked = json.loads(admission.read_text())
    assert checked['passed'] and checked['canonical_inputs'] == 129 and checked['private_environments'] == 258
    assert checked['uid'] == checked['gid'] == 0 and checked['cache_unchanged_after_all_mutations']
    config = json.loads((Path(spec['prepared']) / 'run-config.json').read_text())
    seed = Path(config['native_pip_seed'])
    assert sha(seed / 'seed.json') == spec['native_pip_seed_manifest_sha256']
    manifest = json.loads((seed / 'seed.json').read_text())
    assert all(sha(seed / p) == row['sha256'] for p, row in manifest['files'].items())
    from inference_adk_qat_mtp_adk import validate_inputs
    validate_inputs(spec, draft_tokens=4)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES += ('actor_stderr.log',)
    runner = Path(spec['cache_fork_runner'])
    assert sha(runner) == spec['cache_fork_runner_sha256']
    runpy.run_path(str(runner), run_name='__main__')
