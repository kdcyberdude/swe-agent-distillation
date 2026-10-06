"""Actual full-policy 32768 capacity12 backward with actor93 native Marlin forwards."""

from types import FunctionType
import qat_bf16_context32k_backward_v12 as _frozen12
import qat_bf16_recomputed_policy_v25 as factory
import qat_recomputed_serial_update_v25 as learner
import qat_actor_native_marlin_linear_v4 as native
from qat_actor_eager_native_norm_forward_v2 import norm_readout
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction

for name, value in _frozen12.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

RUN_ID = 'BF16CONTEXT32KBACKWARD20'
OUT = ROOT / 'grpo_workstation_lab/experiments' / RUN_ID
MANIFEST = OUT / 'manifest.json'
UNIT = 'grpo-lab-bf16context32kbackward20.service'

for name, value in _frozen12.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen12.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_bound_execution_gate = execution_gate
_bound_run = run
_original_atomic_new_json = atomic_new_json


def execution_gate():
    manifest = _bound_execution_gate()
    runtime_path = Path(manifest['update_runtime_contract_path'])
    proof_path = Path(manifest['checkpoint_full_hash_proof'])
    for path in (runtime_path, proof_path):
        relative = str(path.resolve().relative_to(ROOT))
        if manifest['source_sha256'].get(relative) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError('Native-forward capacity runtime/checkpoint proof is not source pinned')
    runtime = json.loads(runtime_path.read_text())
    if (manifest.get('factory') != 'qat_bf16_recomputed_policy_v25'
            or manifest.get('prompt_tokens') != PROMPT_TOKENS
            or manifest.get('action_tokens') != OUTPUT_TOKENS
            or manifest.get('rank') != 32 or manifest.get('alpha') != 64
            or manifest.get('bf16_reduced_precision_reduction') is not False
            or runtime != manifest.get('training_runtime_contract')
            or any(runtime.get(key) != value for key, value in learner.CONTRACT.items())
            or runtime.get('maximum_segment_tokens') != TOKENS
            or runtime.get('backward_only') is not False):
        raise RuntimeError('Exact factory25 native forward and update25 arithmetic binding required')
    proof = json.loads(proof_path.read_text())
    stat = (ROOT / proof['model_path']).stat()
    if (proof.get('actual_full_sha256') != runtime.get('base_sha256')
            or runtime['base_sha256'] != '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
            or (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            != tuple(proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns'))):
        raise RuntimeError('Existing actual full QAT hash proof/current checkpoint stat changed')
    return manifest


def atomic_new_json(path, payload):
    record = {**payload, 'capacity_factory': 'qat_bf16_recomputed_policy_v25',
              'weighted_norm_forward': 'installed_C_rms_norm', 'weighted_norm_count': 361,
              'unweighted_v_norm_count': 60,
              'unweighted_v_norm_arithmetic': 'installed_C_rms_norm_weight_None',
              'bf16_reduced_precision_reduction': False,
              'capacity_math_matches_update25_contract': True,
              'native_base_projection_forward': learner.CONTRACT['native_base_projection_forward'],
              'native_base_projection_input_gradient': learner.CONTRACT['native_base_projection_input_gradient'],
              'native_base_projection_count': 410, 'native_gpu_cache_scope': 'one_current_layer',
              'native_cpu_cache_scope': 'one_current_layer', 'native_cpu_cache_limit_bytes': 306561024,
              'eager_norm_forward': learner.CONTRACT['eager_norm_forward'],
              'eager_norm_count': 421, 'eager_norm_token_chunk': 1024,
              'eager_norm_input_gradient': learner.CONTRACT['eager_norm_input_gradient'],
              'norm_GPU_cache_release_before_cat_and_VJP': True,
              'native_cache_runtime': native.cache_readout(), 'eager_norm_runtime': norm_readout()}
    if record.get('status') == 'synthetic_capacity_backward_pass':
        record['frozen_base_sentinels_unchanged'] = True
    return _original_atomic_new_json(path, record)


def run():
    with full_precision_bf16_reduction():
        return _bound_run()


if __name__ == '__main__':
    main()
