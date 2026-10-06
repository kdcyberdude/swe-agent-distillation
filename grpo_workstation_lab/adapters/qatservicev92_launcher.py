"""Pinned 32k PP3 training capture service; only the parent may acquire its lease."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import qatservicev91_launcher as prior
from qatservicev92_tmp import TMP, check_tmp_path, create_tmp

ROOT, LAB, MODEL, VLLM, ADAPTERS = prior.ROOT, prior.LAB, prior.MODEL, prior.VLLM, prior.ADAPTERS
EXPERIMENT_ID = 'QATSERVICEV92'
UNIT = 'grpo-lab-qatservicev92.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'qatservicev92_activation_site'
FULL_HASH_PROOF = LAB / 'experiments/BF16CONTEXT32KBACKWARD2/parent_actual_full_model_hash_v1.json'
FULL_HASH_PROOF_SHA = '4083c7b7073582371502681f8b7bee1d128cbfe75c4e584c5c763b2129496c29'
WEIGHT_SHA = prior.WEIGHT_SHA256_RECORDED
PINNED_SHA256 = {key: value for key, value in prior.PINNED_SHA256.items()
                 if 'QATSERVICEV91/' not in key and 'qatservicev91_' not in key}
PINNED_SHA256.update({
    'grpo_workstation_lab/adapters/qatservicev91_launcher.py': '5a8756f555399fea7e495deb8c73bf8b1a1dd116c2a0dbf197cae0d5d1c4b922',
    'grpo_workstation_lab/adapters/qatservicev92_tmp.py': '3bece1761ce5268eb0f7b37ffb43c6401fd4e30b3da0b7280c01bf8325cd808a',
    'grpo_workstation_lab/adapters/qatservicev92_activation_site/sitecustomize.py': 'd4a80fd581dfbe3622c0c50883b9131a158c6a86c3a0723d0f86ea6c1f08d124',
    str(FULL_HASH_PROOF.relative_to(ROOT)): FULL_HASH_PROOF_SHA,
})


def verify_sources():
    for relative, expected in PINNED_SHA256.items():
        path = ROOT / relative
        if not path.is_file() or path.is_symlink() or prior.sha256(path) != expected:
            raise RuntimeError(f'pinned source changed: {relative}')
    weights = MODEL / 'model.safetensors'
    if MODEL.is_symlink() or weights.is_symlink() or not weights.is_file():
        raise RuntimeError('local checkpoint type changed')
    info = weights.stat()
    proof = json.loads(FULL_HASH_PROOF.read_text())
    expected = {'model_path': str(weights.relative_to(ROOT)),
                'actual_full_sha256': WEIGHT_SHA, 'device': info.st_dev,
                'inode': info.st_ino, 'size_bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}
    if (info.st_size != prior.WEIGHT_SIZE or proof.get('kind') != 'actual_CPU_full_checkpoint_hash'
            or any(proof.get(key) != value for key, value in expected.items())):
        raise RuntimeError('prior full checkpoint hash no longer matches current file identity')
    return expected


def argv():
    return prior.argv()


def launch_env(parent):
    env = prior.launch_env(parent)
    env.pop('GRPO_LAB_QATSERVICEV91_ACTIVATION_CAPTURE_DIR')
    for key, value in tuple(env.items()):
        env[key] = value.replace(str(prior.ARTIFACT), str(ARTIFACT)).replace(str(prior.SITE), str(SITE))
    env['GRPO_LAB_CAPTURE_DIR'] = str(ARTIFACT / 'capture')
    env['TMPDIR'] = env['VLLM_RPC_BASE_PATH'] = str(TMP)
    return env


def plan():
    check_tmp_path()
    proof = verify_sources()
    return {'schema_version': 1, 'experiment_id': EXPERIMENT_ID, 'artifact_root': str(ARTIFACT),
            'model_path': str(MODEL), 'service_unit_required': UNIT,
            'argv': argv(), 'environment': launch_env(os.environ), 'source_sha256': PINNED_SHA256,
            'checkpoint_full_hash_proof': str(FULL_HASH_PROOF),
            'checkpoint_full_hash_proof_sha256': FULL_HASH_PROOF_SHA,
            'checkpoint_source_identity': proof, 'checkpoint_rehashed_in_this_launch': False,
            'combined_input_reasoning_output_ceiling_tokens': 32768,
            'context_total_configured_tokens': 32768, 'strict_training_capture_enabled': True,
            'resident_evidence_scope': 'selected_bytes_and_quant_structure',
            'full_resident_weight_equivalence_verified': False,
            'numerical_actor_qualification': False, 'optimizer_admission': False,
            'adapter_state': 'none_loaded; rank_32_serving_cap_only'}


def require_parent_lease():
    parts = [row.split(':', 2) for row in Path('/proc/self/cgroup').read_text().splitlines()]
    if (not os.environ.get('INVOCATION_ID') or not any(
            len(row) == 3 and row[:2] == ['0', ''] and UNIT in Path(row[2]).parts for row in parts)):
        raise RuntimeError('exact parent-owned service invocation/cgroup required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        require_parent_lease()
    data = plan()
    if args.dry_run:
        print(json.dumps(data, indent=2, sort_keys=True))
        return
    # The parent creates the owned experiment root and freezes the launch packet.
    info = ARTIFACT.lstat()
    import stat
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise RuntimeError('parent artifact root is not private')
    for relative in ('imports', 'capture', 'resident', 'cache', 'cache/huggingface',
                     'cache/triton', 'cache/torchinductor', 'cache/torch_extensions', 'cache/cuda', 'cache/vllm'):
        prior.private_directory(ARTIFACT / relative)
    output = ARTIFACT / 'server_config.json'
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(data, stream, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    create_tmp(os.environ['INVOCATION_ID'])
    print(json.dumps({'argv': data['argv'], 'artifact_root': data['artifact_root']}), flush=True)
    os.execve(str(VLLM), data['argv'], data['environment'])


if __name__ == '__main__':
    main()
