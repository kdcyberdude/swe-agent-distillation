"""Separate base-only matched-cast startup for the actual hidden/head observer."""
from types import FunctionType
import qatservicev93_launcher as frozen
from actor93_eager_diagnostic_tmp_v1 import TMP, check_tmp_path, create_tmp

for name, value in frozen.__dict__.items():
    if not name.startswith('__') and name not in ('TMP', 'check_tmp_path', 'create_tmp'):
        globals()[name] = value

EXPERIMENT_ID = 'ACTOR93EAGERDIAGV1'
UNIT = 'grpo-lab-actor93eagerdiagv1.service'
ARTIFACT = LAB / 'experiments' / EXPERIMENT_ID
SITE = ADAPTERS / 'actor93_eager_diagnostic_activation_site_v1'
PINNED_SHA256 = {**frozen.PINNED_SHA256,
    'grpo_workstation_lab/adapters/actor93_eager_diagnostic_tmp_v1.py': '2347931a2795f27156307d78ad182d4899d308bbb56819af4ae8f2d9d75c78a7',
    'grpo_workstation_lab/adapters/actor93_eager_diagnostic_activation_site_v1/sitecustomize.py': '9ac369b5a4ed9da2d19c397bd633c5c38c13127747f598712ad4f84d70b9d981',
    'grpo_workstation_lab/adapters/actor93_eager_head_observer_v1.py': 'e5cff1076bfad12de52b634bd5f7ad836f6d4397c7f512dcf4843286f4460760',
    'grpo_workstation_lab/adapters/actor93_eager_geometry_observer_v1.py': '3b1b4212221fd74541eebff295ba21539d80538fe710df334bf836bee8855b64',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/config/vllm.py': '956b812e5a719bcbfa3a3958801361b38b9c928c96b8c073311bbb96376dfb7a',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/config/compilation.py': 'c9cec5c7200e8e559810ec8c30113ad61dab6780f9f7fb3c116bd0d9b5a43065',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py': 'ead004ca266419cd25f54a7aefc0e20e1eb046f363b7f5cc977e14f52ee44bb1',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/launchers/cli_args.py': '859704a8c7d0e0769a7b92c5bdc269bbfc391cb39487c3fb579064a683bd3e34',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py': 'ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92',
}

for name, value in frozen.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is frozen.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_base_plan = plan


def argv():
    values = frozen.argv()
    index = values.index('--compilation-config')
    values = values[:index] + values[index + 2:]
    values.remove('--enable-prefix-caching')
    return values + ['--no-enable-prefix-caching', '--enforce-eager',
        '--max-num-batched-tokens', '2048', '--enable-chunked-prefill',
        '--enable-prompt-tokens-details', '--compilation-config',
        '{"custom_ops":["none"],"inductor_compile_config":{"emulate_precision_casts":true}}']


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
        'arithmetic': 'fresh_eager_no_prefix_custom_ops_none_precision_casts_configured_true'
        ,'compiled_actor93_arithmetic_equivalence_verified': False, 'host_ram_total_bound_gib': 64,
        'optimizer_admission': False, 'adapter_state': 'none_loaded; rank32_serving_cap_only',
        'request_geometry': 'Fresh neutral firstcallP1302/max183 and lateP12109/max8/seed2026092900; historical target tokens observed, no forced tokens; actual prefix IDs saved'
        ,'actual_generation_prefix_must_equal_history': False}


if __name__ == '__main__':
    main()
