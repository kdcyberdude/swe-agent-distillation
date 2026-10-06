"""Separate matched-cast actor loading the genuine published update22 adapter."""
import json
from types import FunctionType
import qatservicev93_launcher as frozen
import postupdate22_controls_v1 as controls
from postupdate22_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEACTOR22V1'
UNIT = 'grpo-lab-postupdateactor22v1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate22_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate22_controls_v1.py': 'c3b19a8a84eac37425d6d087ec031dc01c7e75b87ac4db325b944dce45cbac76',
    'grpo_workstation_lab/adapters/postupdate22_tmp_v1.py': '3b6cc9b547f149b5b3019cb2e78c908c6ccbed66b3ed6eabddcb052515fbd73f',
    'grpo_workstation_lab/adapters/postupdate22_resident_hook_v1.py': '8daa715ef360e39079e8292bda714e0ec31cfeedb35f36ee463ab122c4c70522',
    'grpo_workstation_lab/adapters/postupdate22_activation_site_v1/sitecustomize.py': '3e733f1716e6d6802ba412cfe47fce0d378b8491e912c157f87acd3e176b735f',
    'grpo_workstation_lab/reports/k6_matched_cast22_actual_runtime_contract_CPU_v1.json': 'ecf7324417eed22bd2e8e09214e8b7b93cb5f0344e7c1f392941eb24219d01e9',
    'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v22.py': '9c290589c0812d78c61d044b58628806f77070be8ac840ecaf94cde94e1bec7c',
    'grpo_workstation_lab/adapters/k6_restore_only_v22.py': '5dac8400d5d48dff0a0a219ecdccf1d149b4d1ffa2183ae70960564ef9dd0de0',
    'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v22.py': 'b7ca0d7c39cd38d506d4afe4bfc51aa49458bc8a17459c335e9955670f415135',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_rmsnorm_v1.py': '5e8fb7cc5c9afab31fed853188b809b07853bbac6e04e2ea6438c57ebf5a2d19',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/lora_weights.py': '300249f2f58a7bae51c840bf9cec9866653e085b0a6efa0c09a927fd44d9f6cc',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/peft_helper.py': '274cc0fee2d70f34226304ff46a950bf8f8c71ab709ae33147cdf7b351a329c3',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/model_manager.py': '6695bb7d6373d8f29bb13d6ae31e2ef2a98f8c23a6f37f9147d67cafca5f3302',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/worker_manager.py': '7807187ddfd128f6a6dc31820b435dc954f2e9122d254ce7d6484b44076e3522',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/layers/column_parallel_linear.py': '317e651f98f461da3037853d7970297e19f1423a1f04dd14cb151f4ece8a028d',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_v_rsqrt_v1.py': '38116a0d047dacb7db5223625b8ce1e610c254ea3c066c49674cd64528fb621a',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v1.py': '7d029362dd395b06809aeb36a5c71b8f13449ac1db7bfb7f03f684fb5fd71b2b',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py': '4e70883495c32790a758035be44cff823f366e6e5fa2f41498c6d57dab467022',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v4_CPU_candidate.json': '0655beed4edc75fb70a21be2c31a9058689d282a3b758b72e6d12e8e4973d7b0',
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
            raise ValueError('complete six-rank zero-step restore22 proof required before serving')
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
