"""Separate base-only matched-cast startup for the actual hidden/head observer."""
from types import FunctionType
import qatservicev93_launcher as frozen
from postupdate17_base_diagnostic_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'POSTUPDATEBASE17DIAGV1'
UNIT = 'grpo-lab-postupdatebase17diagv1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'postupdate17_base_diagnostic_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/postupdate17_base_diagnostic_tmp_v1.py': '6b10a1adbd380063f44b17aac35946a222a0c20facc5035297840e54b3870947',
    'grpo_workstation_lab/adapters/postupdate17_base_diagnostic_activation_site_v1/sitecustomize.py': '06280c8c94253c653fc780b425b77a0b1d019de842bd5c2fb1c2ff5715aeb607',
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
        'original_fresh93_request_geometry': '12109prompt/max8/seed2026092900 unchanged neutral request; target519 observed, no forced tokens'}


if __name__ == '__main__':
    main()
