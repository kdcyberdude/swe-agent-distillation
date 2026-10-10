"""Default-off successor: exact V2 render repair, earned checkpoint mount stat."""
import hashlib
import importlib.util
from pathlib import Path

_mount_here = Path(__file__).resolve().parent
_mount_old = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-'
_mount_new = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_mount_refs = {
    'fresh_root_fullhash': dict(path=str(_mount_here / 'large-SFT-postrestart-checkpoint-fullhash-20261010-result-v1.json'), bytes=1135,
        sha256='df6695568dc945c594adeab872235e492bcbc96af9f6ca3aa2a8026680c66cb0'),
    'old_fullhash': dict(path=str(_mount_here / 'grpo31-current-BASE-model-full-hash-and-identity-resume-20261008-result-v1.json'), bytes=1425,
        sha256='68c76bfd4686c0a979fd34627e64d85540825af94ae4e1dd426685b8f724dc1b'),
    'old_ledger': dict(path=str(_mount_here / 'sft31-packed-layer-owner-full-v1-plan.json'), bytes=158670,
        sha256='66d30c3938d5008e22e8ddc9813ead02988dd5ea03b88b842415ef80724737f6')}


def _mount_pinned(item):
    path = Path(item['path'])
    require(path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], 'Exact mount metadata pin')
    return read(path)


def validate_mount_transition(plan, earned_identity=None):
    refs = plan['checkpoint_mount_prerequisites']
    require(set(refs) == set(_mount_refs) | {'new_ledger'}
            and all(refs[key] == value for key, value in _mount_refs.items()), 'Exact old/fresh mount proof providers')
    fresh, old, ledger = (_mount_pinned(refs[key]) for key in ('fresh_root_fullhash', 'old_fullhash', 'old_ledger'))
    new = _mount_pinned(refs['new_ledger'])
    require(Path(refs['new_ledger']['path']) == HERE / (PREFIX + 'ledger-v1.json'), 'Exact new private metadata ledger')
    identity = ledger['checkpoint_identity']
    expected = {**identity, 'stat': fresh['current_stat']}
    stat = Path(identity['path']).stat()
    require(fresh['passed'] is True and fresh['only_stat_device_changed'] is True
            and fresh['fd_and_path_stats_unchanged'] is True and fresh['full_payload_byte_identity_verified'] is True
            and fresh['full_checkpoint_passes'] == 1 and fresh['qualification_promoted'] is False
            and fresh['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            and fresh['current_stat'] == [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]
            and fresh['retained_stat'] == identity['stat']
            and fresh['current_stat'][1:] == identity['stat'][1:]
            and fresh['current_stat'][0] != identity['stat'][0], 'Fresh root full-byte proof earns only mount device transition')
    require(old['status'] == 'pass' and old['original_full_hash_matches'] is True
            and old['full_payload_hash_freshly_recomputed'] is True and old['model_modified'] is False
            and fresh['model_path'] == old['model_path'] == identity['path']
            and old['current_file_identity'] == dict(device=identity['stat'][0], inode=identity['stat'][1],
                size=identity['stat'][2], mtime_ns=identity['stat'][3])
            and fresh['full_SHA256'] == old['sha256'] == '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
            and fresh['header_SHA256'] == identity['header_sha256']
            and fresh['current_stat'][2] == old['bytes'] == identity['bytes'], 'Old and fresh exact checkpoint byte identity')
    require(plan['checkpoint_identity'] == expected and new == {**ledger, 'checkpoint_identity': expected},
            'Only checkpoint device stat changes; all ledger geometry, arithmetic and policy remain exact')
    if earned_identity is not None:
        require(earned_identity == identity, 'Protected checkpoint transition starts at actual earned identity')
    return expected


_mount_provider = _mount_here / (_mount_old + 'worker-v2.py')
if hashlib.sha256(_mount_provider.read_bytes()).hexdigest() != '8dc38737e4a2aca7eeb59ef83d7e417358efef4eeba46e4240e9acf907eecd6d':
    raise ValueError('Frozen actual V2 renderer provider')
_mount_spec = importlib.util.spec_from_file_location('exact_frozen_V2_mount_provider', _mount_provider)
_mount_v2 = importlib.util.module_from_spec(_mount_spec); _mount_spec.loader.exec_module(_mount_v2)
_mount_source = _mount_v2.seams.change(_mount_v2._fix_rendered, (
    ("PREFIX = '" + _mount_old + "'", "PREFIX = '" + _mount_new + "'"),
    ("f'prepare-{mode}-v2.json'", "f'prepare-{mode}-v1.json'"),
    ("f'admitted-{mode}-v2.json'", "f'admitted-{mode}-v1.json'"),
    ("PREFIX + 'controller-v2.py'", "PREFIX + 'controller-v1.py'"),
    ("'combined_actual_prerequisites'))", "'combined_actual_prerequisites', 'checkpoint_identity', 'checkpoint_mount_prerequisites'))"),
    ("exec(compile(_admission_source, str(ENTRY) + ':checked_continuous_admission', 'exec'), globals())",
     "_admission_source = seams.change(_admission_source, (('    changed = EARNED_FIELD_CHANGES', \"    validate_mount_transition(plan, earned['checkpoint_identity'])\\n    changed = EARNED_FIELD_CHANGES\"),))\nexec(compile(_admission_source, str(ENTRY) + ':checked_continuous_admission', 'exec'), globals())")))
exec(compile(_mount_source, __file__ + ':whole_V2_mount_inverse', 'exec'), globals())
