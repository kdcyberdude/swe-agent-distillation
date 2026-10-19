"""Require complete transform/preload gates before the unchanged MTP4 campaign."""
import argparse
import json
from pathlib import Path
import runpy
import sys

from inference_adk_setup_profile import sha
from inference_adk_qat_mtp_adk import validate_inputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    proofs = {}
    for name in ['combined_cohort_gate', 'combined_preload_gate']:
        path = Path(spec[name])
        assert sha(path) == spec[name + '_sha256']
        proofs[name] = json.loads(path.read_text())
        assert proofs[name]['passed']
    cohort, preload = proofs['combined_cohort_gate'], proofs['combined_preload_gate']
    assert cohort['canonical_inputs'] == cohort['reused_native_controls'] == 129
    assert cohort['cache_verified_after_all_mutations'] and cohort['seed_verified_after_all_mutations']
    assert preload['uid'] == preload['gid'] == 0 and preload['preload_seconds'] < 180
    assert preload['async_private_forks'] == 2 and preload['parent_single_threaded']
    config = json.loads((Path(spec['prepared']) / 'run-config.json').read_text())
    assert sha(Path(config['shared_git_seed']) / 'manifest.json') == spec['shared_git_seed_manifest_sha256']
    assert sha(Path(config['combined_snapshot_cache']) / 'manifest.json') == spec['snapshot_cache_manifest_sha256']
    seed = Path(config['native_pip_seed'])
    assert sha(seed / 'seed.json') == spec['native_pip_seed_manifest_sha256']
    manifest = json.loads((seed / 'seed.json').read_text())
    assert all(sha(seed / name) == row['sha256'] for name, row in manifest['files'].items())
    validate_inputs(spec, draft_tokens=4)
    controller = Path(spec['cache_fork_runner'])
    assert sha(controller) == spec['cache_fork_runner_sha256']
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES += ('actor_stderr.log',)
    runpy.run_path(str(controller), run_name='__main__')
