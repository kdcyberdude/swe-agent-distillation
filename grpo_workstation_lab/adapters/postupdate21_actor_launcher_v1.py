"""Separate matched-cast actor loading the genuine published update21 adapter."""
import json
from types import FunctionType
import qatservicev93_launcher as frozen
import postupdate21_controls_v1 as controls
from postupdate21_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEACTOR21V1'
UNIT = 'grpo-lab-postupdateactor21v1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate21_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate21_controls_v1.py': '7dd1453fd038d610eaf384896d0effba22ab4d7b89050f3a3ad20cbc5586f70e',
    'grpo_workstation_lab/adapters/postupdate21_tmp_v1.py': '025a19f4e9bea89fe5a5e477493199d827882c252919acaaebdc999366a55477',
    'grpo_workstation_lab/adapters/postupdate21_resident_hook_v1.py': 'c0013dd1b129192c3dd1e5f45262bdf51a729065724b18219b4629078fe0a161',
    'grpo_workstation_lab/adapters/postupdate21_activation_site_v1/sitecustomize.py': 'af11ae45c0690ce11413c9aac5e1829c2ba79a829f928b42d11ce53fc81c9408',
    'grpo_workstation_lab/reports/k6_matched_cast21_actual_runtime_contract_CPU_v1.json': '176431b7b4f8bf123ac7fc9c991e6d3b7ebed423d4d02af5e51504b78fe5656c',
    'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v21.py': '4d47e94bec2f15d8990bb114fe2e6f757afee5a470895e3efa0d29b3f988df45',
    'grpo_workstation_lab/adapters/k6_restore_only_v21.py': 'c484260b31b5ced20d56771cd9adb3d730840e2dd88351cf912872c0cd8f5b97',
    'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v21.py': '60df3a1736f88f463986ef6ffe5b7e7a9bede9e98a348bdfd88f62a5d54c745d',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_rmsnorm_v1.py': '5e8fb7cc5c9afab31fed853188b809b07853bbac6e04e2ea6438c57ebf5a2d19',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/lora_weights.py': '300249f2f58a7bae51c840bf9cec9866653e085b0a6efa0c09a927fd44d9f6cc',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/peft_helper.py': '274cc0fee2d70f34226304ff46a950bf8f8c71ab709ae33147cdf7b351a329c3',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/model_manager.py': '6695bb7d6373d8f29bb13d6ae31e2ef2a98f8c23a6f37f9147d67cafca5f3302',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/worker_manager.py': '7807187ddfd128f6a6dc31820b435dc954f2e9122d254ce7d6484b44076e3522',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/layers/column_parallel_linear.py': '317e651f98f461da3037853d7970297e19f1423a1f04dd14cb151f4ece8a028d',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_v_rsqrt_v1.py': '38116a0d047dacb7db5223625b8ce1e610c254ea3c066c49674cd64528fb621a',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v1.py': '7d029362dd395b06809aeb36a5c71b8f13449ac1db7bfb7f03f684fb5fd71b2b',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v1_independent_CPU_source_review_v1.json': 'd93f84eac8a60f3ad6ea36a72f1acc068a25709c604a854df229aafdfd4a75a7',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v3.py': '63265fe49efd7b47bb5d3c25f6eb409bf3ddae53afd2422710431fb607039e40',
    'grpo_workstation_lab/reports/k6_native_marlin_actual_segment_registry_v2.json': 'dbba2056c17fb0b9b913fb12c028ae235314fb59bb9a6c3468e1682781890f4a',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v3_CPU_candidate.json': '7131e028eb5120e16cf6f273e59e6373646428b1d5636d9c56151e31b574c7d3',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v2_independent_CPU_source_review_v1.json': '8f4b847b83e33012e6133a43aa5fee0c9f82afcb3ca8391b5bccd99ce33d74f8',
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
            raise ValueError('complete six-rank zero-step restore21 proof required before serving')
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
