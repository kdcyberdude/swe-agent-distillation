"""Separate base-only matched-cast startup for the actual hidden/head observer."""
from types import FunctionType
import qatservicev93_launcher as frozen
from postupdate16_base_diagnostic_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEBASE16DIAGV1'
UNIT = 'grpo-lab-postupdatebase16diagv1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate16_base_diagnostic_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate16_base_diagnostic_tmp_v1.py': '0a6551c8873eee67c6eb739bf4ba6b70c92347abfc2afb5d338eff80a6f84fb7',
    'grpo_workstation_lab/adapters/postupdate16_base_diagnostic_activation_site_v1/sitecustomize.py': '1e1ffbbf7ff28a2495c3c474e21892c1c5eda1991cae8d00090d9a8158d5a57c',
    'grpo_workstation_lab/adapters/vllm30_actual_head_row_observer_v1.py':
        '16612ed17e2e44c5c0b21c418805b87616b1672389170e8ab2505b22ea604178'}

for name, value in frozen.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is frozen.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_base_plan = plan


def argv():
    return frozen.argv()


def launch_env(parent):
    env = frozen.launch_env(parent)
    for key, value in tuple(env.items()):
        env[key] = value.replace(str(frozen.ARTIFACT), str(ARTIFACT)).replace(str(frozen.SITE), str(SITE))
    env['TMPDIR'] = env['VLLM_RPC_BASE_PATH'] = str(TMP)
    for key in ('GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG', 'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256'):
        if key not in parent:
            raise ValueError('root frozen observer config and SHA required')
        env[key] = parent[key]
    return env


def plan():
    return {**_base_plan(), 'purpose': 'actual_base_actor_hidden_head_diagnostic_only',
        'arithmetic': 'unchanged_actor93_emulate_precision_casts_true',
        'optimizer_admission': False, 'adapter_state': 'none_loaded; rank32_serving_cap_only',
        'original_fresh93_request_geometry': '1302prompt/max183/seed2026092900 unchanged neutral request; no forced tokens'}


if __name__ == '__main__':
    main()
