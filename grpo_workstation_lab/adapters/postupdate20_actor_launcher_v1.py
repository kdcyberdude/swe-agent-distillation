"""Separate matched-cast actor loading the genuine published update20 adapter."""
import json
from types import FunctionType
import qatservicev93_launcher as frozen
import postupdate20_controls_v1 as controls
from postupdate20_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEACTOR20V1'
UNIT = 'grpo-lab-postupdateactor20v1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate20_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate20_controls_v1.py': '42f408e75666c1af32ad623ed3ea623a2cecaaef559195d71d0377cd3b1580c2',
    'grpo_workstation_lab/adapters/postupdate20_tmp_v1.py': 'b821931fddbbaf32a37cf235f82a7fa736a6f17e761517d45049328b17bcd365',
    'grpo_workstation_lab/adapters/postupdate20_resident_hook_v1.py': '1ca7a7090db9b271255180c4911c9c9b1bf61394587ec47ff4b42c6b9eeb80f7',
    'grpo_workstation_lab/adapters/postupdate20_activation_site_v1/sitecustomize.py': 'a2ccafa947ee252634842f41211f9b9a45861e27ed2fa9a86db2b592ff6c226f',
    'grpo_workstation_lab/reports/k6_matched_cast20_actual_runtime_contract_CPU_v1.json': 'dbd43c8b88308fd61bc19060762a63eb9c205b95003b3f3fc6c5e6c92e844d59',
    'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v20.py': '5b03ebdbf254f10bfbd6125d124924264e0d1b669f61037e985307b6ee2ec563',
    'grpo_workstation_lab/adapters/k6_restore_only_v20.py': '4e3e8dce05fa2d7405e9303558d6d71fe92cad6bc5d031891dc1fa29a7700a11',
    'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v20.py': 'f6e2f0dca4954e93f2a1590e48fa025d042f949714f9a5b5681dec6e8dd2e3ac',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_rmsnorm_v1.py': '5e8fb7cc5c9afab31fed853188b809b07853bbac6e04e2ea6438c57ebf5a2d19',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/lora_weights.py': '300249f2f58a7bae51c840bf9cec9866653e085b0a6efa0c09a927fd44d9f6cc',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/peft_helper.py': '274cc0fee2d70f34226304ff46a950bf8f8c71ab709ae33147cdf7b351a329c3',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/model_manager.py': '6695bb7d6373d8f29bb13d6ae31e2ef2a98f8c23a6f37f9147d67cafca5f3302',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/worker_manager.py': '7807187ddfd128f6a6dc31820b435dc954f2e9122d254ce7d6484b44076e3522',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/layers/column_parallel_linear.py': '317e651f98f461da3037853d7970297e19f1423a1f04dd14cb151f4ece8a028d',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_v_rsqrt_v1.py': '38116a0d047dacb7db5223625b8ce1e610c254ea3c066c49674cd64528fb621a',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v1.py': '7d029362dd395b06809aeb36a5c71b8f13449ac1db7bfb7f03f684fb5fd71b2b',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v1_independent_CPU_source_review_v1.json': 'd93f84eac8a60f3ad6ea36a72f1acc068a25709c604a854df229aafdfd4a75a7',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v2.py': '5ae8f77d58032808fe8f64919f930b0d321ccbd6382ccf267955c46069034a1a',
    'grpo_workstation_lab/reports/k6_native_marlin_actual_segment_registry_v2.json': 'dbba2056c17fb0b9b913fb12c028ae235314fb59bb9a6c3468e1682781890f4a',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v2_CPU_candidate.json': '85da762901cba74e2bc578dac9e4583688c33013d26cd83c15e3b89e1aa4cc43',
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
            raise ValueError('complete six-rank zero-step restore20 proof required before serving')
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
