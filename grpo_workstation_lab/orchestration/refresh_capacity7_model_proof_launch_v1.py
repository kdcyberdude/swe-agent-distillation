"""Refresh the reboot-dependent checkpoint proof and launch prepared attempt7."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import launch_bf16_context32k_backward_v7 as launch7
O = G / 'experiments/BF16CONTEXT32KBACKWARD7'
load = lambda path: json.loads(path.read_text())


def main():
    assert not (O / 'launch.json').exists()
    packet = load(O / 'candidate_package.json')
    old_proof = load(R / packet['model_full_hash_proof_path'])
    model = R / old_proof['model_path']
    before = model.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (
        old_proof['inode'], old_proof['size_bytes'], old_proof['mtime_ns'])
    p.create(O / 'parent_prelaunch_stat_rejection_v1.json', {
        'prior_proof_device': old_proof['device'], 'current_device': before.st_dev,
        'outcome': 'original stat gate rejected; no GPU launch',
        'remaining_stat_matches': True, 'model_content_not_assumed': True})
    digest = hashlib.sha256()
    started = time.monotonic()
    with model.open('rb') as stream:
        while block := stream.read(8 * 1024**2):
            digest.update(block)
    after = model.stat()
    assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) == (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    assert digest.hexdigest() == old_proof['actual_full_sha256']
    proof_path = O / 'parent_actual_postreboot_full_model_hash_v1.json'
    p.create(proof_path, {'utc': datetime.now(timezone.utc).isoformat(),
        'model_path': old_proof['model_path'], 'actual_full_sha256': digest.hexdigest(),
        'device': after.st_dev, 'inode': after.st_ino, 'size_bytes': after.st_size,
        'mtime_ns': after.st_mtime_ns, 'hash_elapsed_seconds': time.monotonic()-started,
        'previous_full_hash_proof_sha256': packet['model_full_hash_proof_sha256'],
        'GPU_CUDA_HTTP_Docker_execution': False})
    p.create(O / 'parent_pre_postreboot_hash_package_v1.json', packet)
    packet['model_full_hash_proof_path'] = str(proof_path.relative_to(R))
    packet['model_full_hash_proof_sha256'] = p.sha(proof_path)
    packet['source_sha256'][str(proof_path.relative_to(R))] = p.sha(proof_path)
    archive = O / 'candidate_sources' / proof_path.relative_to(R)
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(proof_path, archive)
    archive.chmod(0o400)
    (O / 'candidate_package.json').write_text(json.dumps(packet, sort_keys=True, indent=2)+'\n')
    launch7.launch('f2204cea3a50eadba6ac03b03f723e56440954af17746ecd07dd15c7999bf702')
    owner = load(O / 'parent_owned_v1.json')
    p.identity(p.Ops(), owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    manifest = load(O / 'manifest.json')
    review_path = G / 'reports/capacity5_backward_memory_focused_second_look_v1.json'
    review = load(review_path)
    assert review['capacity_diagnostic_decision'] == 'approved'
    for relative, digest in review['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    p.create(O / 'parent_custom_backward_review_admission_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'invocation_id': owner['invocation_id'],
        'original_owner': owner, 'manifest_sha256': p.sha(O / 'manifest.json'),
        'source_sha256': manifest['source_sha256'], 'review_path': str(review_path.relative_to(R)),
        'review_sha256': p.sha(review_path), 'optimizer_steps': 0,
        'scope': 'One synthetic full32768 capacity measurement; no actor/optimizer qualification'})
    print(json.dumps({'postreboot_model_full_hash_matches': True,
        'original_owner': owner, 'scoped_review_bound': True}))


if __name__ == '__main__':
    main()
