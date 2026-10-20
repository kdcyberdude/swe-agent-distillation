"""Gate the immutable Git seed before the original QAT/native-MTP4 campaign."""
import argparse
import json
from pathlib import Path

from inference_adk_setup_profile import sha


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    gate = Path(spec['shared_git_CPU_gate'])
    assert sha(gate) == spec['shared_git_CPU_gate_sha256']
    proof = json.loads(gate.read_text())
    assert proof['passed'] and proof['preload_seconds'] < 45 and proof['async_private_forks'] == 2
    config = json.loads((Path(spec['prepared']) / 'run-config.json').read_text())
    assert sha(Path(config['shared_git_seed']) / 'manifest.json') == spec['shared_git_seed_manifest_sha256']
    seed = Path(config['native_pip_seed'])
    assert sha(seed / 'seed.json') == spec['native_pip_seed_manifest_sha256']
    manifest = json.loads((seed / 'seed.json').read_text())
    assert all(sha(seed / path) == row['sha256'] for path, row in manifest['files'].items())
    from inference_adk_qat_mtp_adk import main
    main(draft_tokens=4)
