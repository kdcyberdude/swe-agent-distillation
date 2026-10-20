"""Validate the witnessed immutable pip seed before the standard MTP4 runner."""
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
    config = json.loads((Path(spec['prepared']) / 'run-config.json').read_text())
    seed = Path(config['native_pip_seed'])
    assert sha(seed / 'seed.json') == spec['native_pip_seed_manifest_sha256']
    manifest = json.loads((seed / 'seed.json').read_text())
    assert all(sha(seed / p) == row['sha256'] for p, row in manifest['files'].items())
    from inference_adk_qat_mtp_adk import main
    main(draft_tokens=4)
