"""Private original admission with one refreshed graphics-epoch authority seam."""
import hashlib
import json
from pathlib import Path

import e2b_offpolicy_admission_v1 as original
from e2b_owner_snapshot_v2 import EXCLUDED_UUID, process_identity

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'e2b_offpolicy_admission_v1.py'
SOURCE_SHA = 'cc0950a8029c207a78bdebc28c4cf71fe4073ead35769333d1e09803f3d36df4'
PROBE = HERE / 'e2b-grpo-session-resume-20261008-root-compute-owner-probe-v1.json'
PROBE_SHA = 'ea3b9c9c11cba97146963d05cd874504f85f41b089ffb82e85336c1c30444fcf'
INSTALLED = False


def graphics_epoch_gate(packet, proof):
    require = original.require
    binding = packet['graphics_epoch_rebinding']
    require(binding['root_compute_probe'] == {'path': str(PROBE), 'sha256': PROBE_SHA}
            and packet['source_sha256'].get(str(PROBE)) == PROBE_SHA
            and hashlib.sha256(PROBE.read_bytes()).hexdigest() == PROBE_SHA,
            'Pinned root-authorized graphics epoch probe required')
    probe = json.loads(PROBE.read_text())
    old, current = proof['qualified_graphics_session'], packet['graphics_session']
    require(binding['previous_qualified_identity'] == old
            and current['allowed_training_graphics_gpus'] == old['allowed_training_graphics_gpus'] == [0]
            and current['expected_sole_compute_uuid'] == old['expected_sole_compute_uuid'] == EXCLUDED_UUID
            and probe['sole_compute_UUID'] == EXCLUDED_UUID and probe['compute_GPU0_or_GPU2'] is False,
            'Original graphics-only/excluded-GPU6 envelope changed')
    expected = {'pid': probe['pid'], 'start_ticks': probe['start_ticks'], 'UID': probe['uid'],
                'argv_sha256': probe['cmdline_sha256'], 'cwd': probe['cwd'], 'exe': probe['exe']}
    require(all(current[key] == value for key, value in expected.items())
            and all(current[key] == old[key] for key in ('UID', 'boot_id', 'argv_sha256', 'cwd', 'exe')),
            'Fresh process does not share the exact qualified graphics context')
    require(process_identity(current['pid']) == {key: current[key] for key in
            ('pid', 'start_ticks', 'UID', 'boot_id', 'argv_sha256', 'cwd', 'exe')},
            'Fresh graphics epoch changed before admission')
    return True


def source():
    raw = SOURCE.read_bytes()
    original.require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA, 'Frozen original admission changed')
    code = raw.decode()
    before = "packet['graphics_session']==proof['qualified_graphics_session']"
    after = '_graphics_epoch_gate(packet, proof)'
    original.require(code.count(before) == 1, 'Unique graphics epoch admission seam changed')
    return code.replace(before, after), before, after


def install():
    global INSTALLED
    if INSTALLED:
        return
    code, _, _ = source()
    namespace = {'__name__': '_e2b_committed_graphics_admission', '__file__': str(SOURCE),
                 '_graphics_epoch_gate': graphics_epoch_gate}
    exec(compile(code, str(SOURCE) + ':exact-refreshed-graphics-epoch', 'exec'), namespace)
    original.preflight = namespace['preflight']
    import e2b_offpolicy_learner_v1 as learner
    from e2b_committed_sampler_resume_20261008 import validate_committed
    learner.preflight = original.preflight
    original_core = learner.core
    def core():
        value = original_core()
        density = value.validate_observed_density
        def checked_density(*args, **kwargs):
            validate_committed(kwargs['witness'])
            return density(*args, **kwargs)
        value.validate_observed_density = checked_density
        return value
    learner.core = core
    INSTALLED = True
