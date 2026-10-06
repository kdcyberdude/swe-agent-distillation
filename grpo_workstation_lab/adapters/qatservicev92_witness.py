"""Fresh service/selected-byte witness; full resident equivalence remains unproved."""
import json
import os
from pathlib import Path

import qatservicev92_launcher as launcher
import real5_live_witness_v1 as original
import vllm30_v2_natural14_live_witness_v1 as resident
from vllm30_v2_resident_identity_32k_v1 import check_small_source_pins, VLLM_ROOT

CGROUP = f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{launcher.UNIT}'


def stable(row):
    return {key: value for key, value in row.items() if key != 'unit_processes'} | {
        'unit_processes': [{key: value for key, value in process.items() if key != 'start_time_ns'}
                           for process in row['unit_processes']]}


class ServiceWitness(original.ServiceWitness):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.unit != launcher.UNIT or self.config_path != launcher.ARTIFACT / 'server_config.json':
            raise ValueError('exact training service required')
        self.first_selected = None
        self.selected = None

    def __call__(self):
        live = super().__call__()
        source = launcher.verify_sources()
        for directory in (launcher.ARTIFACT, *(launcher.ARTIFACT / name for name in ('capture', 'resident', 'imports'))):
            resident._private_dir(directory)
        raw_main_env = (Path('/proc') / str(live['main_pid']) / 'environ').read_bytes().split(b'\0')
        if (f'GRPO_LAB_CAPTURE_DIR={launcher.ARTIFACT / "capture"}'.encode() not in raw_main_env
                or f'PYTHONPATH={launcher.SITE}:{launcher.ADAPTERS}'.encode() not in raw_main_env):
            raise ValueError('actual service launch capture environment differs')
        # Only this new opted-in process rebinds the immutable witness's scope.
        resident.UNIT, resident.CGROUP = launcher.UNIT, CGROUP
        resident.PRE_SHA = launcher.FULL_HASH_PROOF_SHA
        snapshot = resident.live_snapshot()
        attestation = resident.attest_pre(properties=snapshot[0], members=snapshot[1],
            compute=snapshot[2], processes=snapshot[3], listener_owners=snapshot[4],
            artifact=launcher.ARTIFACT, check_local=False, require_no_request=False)
        if (attestation['main_pid'] != live['main_pid']
                or attestation['main_start_ticks'] != live['main_start_ticks']
                or attestation['invocation_id'] != live['invocation_id']):
            raise ValueError('live witnesses disagree')
        installed = check_small_source_pins(VLLM_ROOT)
        for pid in (live['main_pid'], *(worker['pid'] for worker in attestation['workers'])):
            scope, _ = resident._json(launcher.ARTIFACT / 'imports' / f'training-scope-{pid}.json')
            if (scope.get('event') != 'training_capture_retained_after_activation'
                    or scope.get('pid') != pid or scope.get('invocation_id') != live['invocation_id']
                    or scope.get('strict_capture_env_present') is not True
                    or scope.get('activation_capture_dir') != str(launcher.ARTIFACT / 'capture')
                    or scope.get('max_model_len') != 32768 or scope.get('base_and_post_request_bound') is not True
                    or scope.get('resident_identity_source_sha256') != launcher.PINNED_SHA256[
                        'grpo_workstation_lab/adapters/vllm30_v2_resident_identity_32k_v1.py']):
                raise ValueError('strict training activation scope differs')
        for worker in attestation['workers']:
            rank, pid = worker['pp_rank'], worker['pid']
            row, digest = resident._json(launcher.ARTIFACT / 'resident' / f'resident-pp{rank}-{pid}.json')
            checkpoint, selected = resident._expected_selected(rank)
            if (digest != worker['resident_sha256'] or row.get('max_model_len') != 32768
                    or row.get('checkpoint') != checkpoint or row.get('selected_tensors') != selected
                    or row.get('installed_source_sha256') != installed
                    or row.get('full_resident_weight_equivalence_verified') is not False):
                raise ValueError('selected resident/source bytes differ')
        attestation.pop('actor_control_plan_sha256', None)
        if self.first_selected is None:
            self.first_selected = stable(attestation)
        elif stable(attestation) != self.first_selected:
            raise ValueError('resident/activation/all-process identity drift')
        # Original process/source/socket witness is observed again after disk checks.
        if super().__call__() != live:
            raise ValueError('service changed while checking selected bytes')
        self.selected = attestation
        return {**live, 'selected_resident_identity_verified': True,
                'checkpoint_source_full_hash_identity_verified': True,
                'checkpoint_source_identity': source,
                'full_resident_weight_equivalence_verified': False,
                'resident_weight_identity_verified': False}
