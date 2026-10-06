"""Separate matched-cast actor loading the genuine published update19 adapter."""
import json
from types import FunctionType
import qatservicev93_launcher as frozen
import postupdate19_controls_v1 as controls
from postupdate19_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEACTOR19V1'
UNIT = 'grpo-lab-postupdateactor19v1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate19_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate19_controls_v1.py': 'a3e7a058e6c87a204ef1601c63eafdc39a52d878ad519e592c61af865ac5dea2',
    'grpo_workstation_lab/adapters/postupdate19_tmp_v1.py': '1d83543a8d8acf5d97e2b659e4372fd77bd37c27264904eb7fc5ae2c0a43ec64',
    'grpo_workstation_lab/adapters/postupdate19_resident_hook_v1.py': '3bc4ff5321c0fd09d95196a1d1bfdc8d49bd7432d8c362c921680ea260577069',
    'grpo_workstation_lab/adapters/postupdate19_activation_site_v1/sitecustomize.py': 'b4260b4e1c9f932a3129e4afdcc71a100ffd6e99b1423a309e36e7374f645531',
    'grpo_workstation_lab/reports/k6_matched_cast19_actual_runtime_contract_CPU_v1.json': '18815c360a0197c8bf9003134834849e48365c6d7f852e16fb86068e598713f2',
    'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v19.py': '353ce3764993aa0f24ca954d5e3d0065c2db9a8e6324bd82cbca92e90eaeecf8',
    'grpo_workstation_lab/adapters/k6_restore_only_v19.py': '10be86d8caeefd37022a390c58fa32460bd4543173991c4f3ec01276950bd5f9',
    'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v19.py': 'f72908814ae5048934b35239ff82b7d22065a8ab172899b6fd95beb52a290eaf',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_rmsnorm_v1.py': '5e8fb7cc5c9afab31fed853188b809b07853bbac6e04e2ea6438c57ebf5a2d19',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/lora_weights.py': '300249f2f58a7bae51c840bf9cec9866653e085b0a6efa0c09a927fd44d9f6cc',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/peft_helper.py': '274cc0fee2d70f34226304ff46a950bf8f8c71ab709ae33147cdf7b351a329c3',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/model_manager.py': '6695bb7d6373d8f29bb13d6ae31e2ef2a98f8c23a6f37f9147d67cafca5f3302',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/worker_manager.py': '7807187ddfd128f6a6dc31820b435dc954f2e9122d254ce7d6484b44076e3522',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/layers/column_parallel_linear.py': '317e651f98f461da3037853d7970297e19f1423a1f04dd14cb151f4ece8a028d',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_v_rsqrt_v1.py': '38116a0d047dacb7db5223625b8ce1e610c254ea3c066c49674cd64528fb621a',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v1.py': '7d029362dd395b06809aeb36a5c71b8f13449ac1db7bfb7f03f684fb5fd71b2b',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v1_independent_CPU_source_review_v1.json': 'd93f84eac8a60f3ad6ea36a72f1acc068a25709c604a854df229aafdfd4a75a7',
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
                or row.get('optimizer_state', {}).get('tensor_count', 0) <= 0
                or not row.get('optimizer_state', {}).get('optimizer_step_values')
                or set(row['optimizer_state']['optimizer_step_values']) != {1.}
                or row.get('adapter_sha256') != export['adapter_tensor_sha256']
                or row.get('consumed_prepared_sha256') != export['consumed_prepared_sha256']):
            raise ValueError('complete six-rank zero-step restore19 proof required before serving')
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
