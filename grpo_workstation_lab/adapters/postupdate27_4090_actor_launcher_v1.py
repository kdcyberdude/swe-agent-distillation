"""Separate compiled actor93 loading an engineering26 adapter; crossbackend pilot only."""
import json
from types import FunctionType
import qatservicev93_launcher as frozen
import postupdate27_controls_v1 as controls
from postupdate27_4090_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEACTOR27_4090V1'
UNIT = 'grpo-lab-postupdateactor27_4090v1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate27_4090_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate27_controls_v1.py': '0029fe997e424d9a6a240e5b88277037bb72830636ebe94b2ae40d73014f224d',
    'grpo_workstation_lab/adapters/postupdate27_tmp_v1.py': 'e1bd8985efa38aa6cd93af08daa831fcc97232faca9a91328b9f2c6b154b8d3f',
    'grpo_workstation_lab/adapters/postupdate27_resident_hook_v1.py': 'f0ec97d8ba540df9df8ad3fe35cd3be8a07241c0c667576ad58794bca47d01aa',
    'grpo_workstation_lab/adapters/postupdate27_activation_site_v1/sitecustomize.py': '8febb50535705f8cd7f0bb61b0f29c4997fe37c1c08f39ad59f388d2990098ce',
    'grpo_workstation_lab/reports/genuine_K6_engineering26_actual_runtime_contract_CPU_v1.json': '3cd2131e3a7f17c47a79dc93e0aaad2a06a3deace6bf6f17002592ecdd405080',
    'grpo_workstation_lab/adapters/qatrecomputed_engineering_update_v26.py': 'ac1228dcceebb4792a33e70be7fc5ba2a67862f8d799ef0f7ea82530b4b7e0ff',
    'grpo_workstation_lab/adapters/k6_engineering_restore_only_v26.py': '8b2468090fb7704de0789832a1beef7539278bcf28c5b4cd1cb87a3e678496e5',
    'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py': 'a5603beb2902164f07e4fee017b5c2d280a2d0977ce919b54c7dd734ccd294f0',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_rmsnorm_v1.py': '5e8fb7cc5c9afab31fed853188b809b07853bbac6e04e2ea6438c57ebf5a2d19',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/lora_weights.py': '300249f2f58a7bae51c840bf9cec9866653e085b0a6efa0c09a927fd44d9f6cc',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/peft_helper.py': '274cc0fee2d70f34226304ff46a950bf8f8c71ab709ae33147cdf7b351a329c3',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/model_manager.py': '6695bb7d6373d8f29bb13d6ae31e2ef2a98f8c23a6f37f9147d67cafca5f3302',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/worker_manager.py': '7807187ddfd128f6a6dc31820b435dc954f2e9122d254ce7d6484b44076e3522',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/layers/column_parallel_linear.py': '317e651f98f461da3037853d7970297e19f1423a1f04dd14cb151f4ece8a028d',
    'grpo_workstation_lab/adapters/qat_actor_matched_cast_v_rsqrt_v1.py': '38116a0d047dacb7db5223625b8ce1e610c254ea3c066c49674cd64528fb621a',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v1.py': '7d029362dd395b06809aeb36a5c71b8f13449ac1db7bfb7f03f684fb5fd71b2b',
    'grpo_workstation_lab/reports/qat_actor_native_marlin_linear_v1_independent_CPU_source_review_v1.json': 'd93f84eac8a60f3ad6ea36a72f1acc068a25709c604a854df229aafdfd4a75a7',
    'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py': '4e70883495c32790a758035be44cff823f366e6e5fa2f41498c6d57dab467022',
    'grpo_workstation_lab/adapters/qat_actor_literal_norm_forward_v1.py': 'a4b0c5b7d2399266ead0f944f9458fab5e40b12187ab4ef190b635b79036cc3a',
    'grpo_workstation_lab/adapters/actor93_actual_norm_audit_capture_v1.py': 'e38c7e476c23b772926082e7649177b1333b1b2230ea9fc932bddb32ba43e434',
    'grpo_workstation_lab/adapters/actor93_norm_audit_literal5376_kernel_v1.py': '201b891d98bbaffa5114fce775239c1113aefcfb660d3f64a64f23a4254e5c96',
    'grpo_workstation_lab/adapters/actor93_qkv_norm_endpoint_reference_v1.py': '2c943f4b3c75ac106837700835ff31e5474450951e8a1748446d7c81ea892bce',
    'grpo_workstation_lab/adapters/actor93_qkv_norm_endpoint_kernels_v1.py': '75365db36641a18b2a7cfc8a7c9c1cb6ae830303e994ed6991f2910ed965623f',
    'grpo_workstation_lab/reports/qat_actor_literal_norm_forward_v1_CPU_candidate.json': '5e5c1f9c064d2b2076456364db938c6ad4b4c6605fba92ad01c83245c18507bd',
    'grpo_workstation_lab/reports/qat_actor_literal_norm_forward_v1_independent_CPU_source_review_v1.json': '61ba09267fc1ef92f769cba88bb4d24408976555fc14f6f18bf8953831a13e68',
    'grpo_workstation_lab/adapters/qat_actor_eager_native_norm_forward_v2.py': '9f136a50c0e724533605bf42a418f2a7d887402d7a4b06038ccf31d2c7de748e',
    'grpo_workstation_lab/reports/qat_actor_eager_native_norm_forward_v2_CPU_candidate.json': '96358ad25321265b937526d0834138bdf6d1a15529d5d33302eca19763684a55',
    'grpo_workstation_lab/reports/qat_actor_eager_native_norm_forward_v1_independent_CPU_source_review24_v1.json': 'd8d4fbc29ea0486f8a8753033b74f725f5562dd2f41c5c16064ced81aa20531a',
    'grpo_workstation_lab/adapters/postupdate27_4090_tmp_v1.py': 'a53f77f27f5e9b5b70c87f7d0098d8d50a48032dc0c4aca1f500cb639b0ce577',
    'grpo_workstation_lab/adapters/postupdate27_4090_activation_site_v1/sitecustomize.py': 'e3ec9c0a4a259d923e6af6bc64412571af7758b8ac9bab5167b982132901e9e0',
    'grpo_workstation_lab/adapters/qatrecomputed_engineering_update_v27.py': 'fc7cc290eb13413517248ebfeeb5b8f2fe205c77a56c14e7c17e296e242d5b49',
    'grpo_workstation_lab/adapters/k6_engineering_restore_only_v27.py': '7cf38395b003332d68f1622dc26460bb04de57061ac92b7f4835b994b84b14bb',
    'grpo_workstation_lab/reports/qatrecomputed_engineering_update_v27_CPU_candidate.json': 'f785169352055750ba14737586863f568855a499b431d28abdeffb00ab922397',
    'grpo_workstation_lab/reports/k6_engineering_restore_only_v27_CPU_candidate.json': '0711fea58be7cae84bfc53a0d8bfc4be040319a23b6ad1ca250fe2aa9336e747',
}

for name, value in frozen.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is frozen.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_base_plan = plan


def argv():
    args = frozen.argv()
    args[args.index('--port') + 1] = '8027'
    return args + ['--lora-modules', f'{controls.ALIAS}={controls.UPDATED}',
        '--lora-dtype', 'bfloat16']


def launch_env(parent):
    env = frozen.launch_env(parent)
    for key, value in tuple(env.items()):
        env[key] = value.replace(str(frozen.ARTIFACT), str(ARTIFACT)).replace(str(frozen.SITE), str(SITE))
    env['CUDA_VISIBLE_DEVICES'] = '2,3,4'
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
            raise ValueError('complete six-rank zero-step restore26 proof required before serving')
        rows.append({'path': str(path), 'sha256': controls.sha(path)})
    return rows


def plan():
    data = _base_plan()
    export = controls.export_identity()
    restore = require_restored_export(export)
    return {**data, 'mode': 'engineering_diagnostic_only', 'canonical_matched_policy_qualified': False, 'serving_scope': 'crossbackend engineering pilot', 'adapter_state': 'exact_updated_export_configured; runtime_load_unverified',
        'adapter': export, 'zero_step_restore_proofs': restore,
        'served_adapter_alias': controls.ALIAS, 'frozen_compactor_alias': controls.MODEL,
        'runtime_loaded_adapter_verified': False,
        'actual_adapter_load_gate': 'all3PP active GPU slot q/v A/scaledB bytes + native request ID/token mapping + neutral raw-score probe'}


if __name__ == '__main__':
    main()
