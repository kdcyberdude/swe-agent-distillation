"""Separate matched-cast actor loading the genuine published update16 adapter."""
import json
from types import FunctionType
import qatservicev93_launcher as frozen
import postupdate16_controls_v1 as controls
from postupdate16_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEACTOR16V1'
UNIT = 'grpo-lab-postupdateactor16v1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate16_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate16_controls_v1.py': 'a2cd347ff11526b2d58c30516a28e6c5d94987f2208905f997208e87d9bb7622',
    'grpo_workstation_lab/adapters/postupdate16_tmp_v1.py': '9b7f413e56031f2235787b3b0c41b88c413801860308ecc3d0897c583993d1ac',
    'grpo_workstation_lab/adapters/postupdate16_resident_hook_v1.py': '27aab851a114819d81837b9389c28b73d8656c34df1f0045c22928f9738b2dd5',
    'grpo_workstation_lab/adapters/postupdate16_activation_site_v1/sitecustomize.py': 'cfb6ca014f29be0a156a6381d1157c2b758ba93fa3fbcac477ce057d5784ef07',
}

for name, value in frozen.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is frozen.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_base_plan = plan


def argv():
    return frozen.argv() + ['--lora-modules', f'{controls.ALIAS}={controls.UPDATED}',
        '--lora-dtype', 'bfloat16']


def launch_env(parent):
    env = frozen.launch_env(parent)
    for key, value in tuple(env.items()):
        env[key] = value.replace(str(frozen.ARTIFACT), str(ARTIFACT)).replace(str(frozen.SITE), str(SITE))
    env['TMPDIR'] = env['VLLM_RPC_BASE_PATH'] = str(TMP)
    observer = parent.get('GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG')
    if observer:
        env['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG'] = observer
        env['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256'] = parent['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256']
    return env


def require_restored_export(export):
    rows = []
    for rank in range(6):
        path = controls.RESTORE / f'rank_{rank}_result.json'
        row = json.loads(path.read_text())
        if (row.get('rank') != rank or row.get('status') != 'restore_only_full_genuine_segment_complete'
                or row.get('optimizer_steps') != 0 or row.get('updates_completed_unchanged') != 1
                or row.get('CPU_CUDA_RNG_exact') is not True
                or row.get('exported_vs_restored_scores_exact') is not True
                or row.get('adapter_sha256') != export['adapter_tensor_sha256']
                or row.get('consumed_prepared_sha256') != export['consumed_prepared_sha256']):
            raise ValueError('complete six-rank zero-step restore16 proof required before serving')
        rows.append({'path': str(path), 'sha256': controls.sha(path)})
    return rows


def plan():
    data = _base_plan()
    export = controls.export_identity()
    restore = require_restored_export(export)
    return {**data, 'adapter_state': 'exact_updated_export_configured; runtime_load_unverified',
        'adapter': export, 'zero_step_restore_proofs': restore,
        'served_adapter_alias': controls.ALIAS, 'frozen_compactor_alias': controls.MODEL,
        'runtime_loaded_adapter_verified': False,
        'actual_adapter_load_gate': 'all3PP active GPU slot q/v A/scaledB bytes + native request ID/token mapping + neutral raw-score probe'}


if __name__ == '__main__':
    main()
