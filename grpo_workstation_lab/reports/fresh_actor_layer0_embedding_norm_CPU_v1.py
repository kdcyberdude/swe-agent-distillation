"""Bounded CPU inspection of the first saved actor stage; no CUDA or model load."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'adapters'))
import marlin_cache_discriminator_v1 as proof

torch.set_num_threads(2)
base = LAB / 'experiments/RESUMTRACENATIVE5090V2/first_divergence'
receipt_path = base / 'pp0_actor_outlier_rows.json'
receipt = json.loads(receipt_path.read_text())
artifact = Path(receipt['tensor_artifact'])
assert proof.digest(artifact) == receipt['tensor_sha256']
assert artifact.stat().st_size <= 32 * 1024**2
assert receipt['query_position'] == 12115 and receipt['physical_M'] == 1 and receipt['actual_positions'] == [12115]
proof.model_identity(LAB / 'reports/root_current_model_full_hash_and_identity_resume_v2.json')
saved = torch.load(artifact, map_location='cpu', weights_only=True)['rows']
records = receipt['records']
selected = [next(r for r in records if r['tensor_key'] == key) for key in ('0', '1', '2')]
assert selected[0]['variable'] == 'buf0' and selected[1]['variable'] == selected[2]['variable'] == 'buf3'
assert selected[0]['side'] == selected[1]['side'] == 'output' and selected[2]['side'] == 'input'
assert selected[0]['kernel'] == selected[1]['kernel'] == 'triton_red_fused__to_copy_embedding_mul_rms_norm_0'
assert selected[2]['family'] == 'marlin' and selected[2]['layer_indices'] == [0]
source = Path(selected[0]['compiled_file'])
assert proof.digest(source) == selected[0]['compiled_source_sha256'] == selected[2]['compiled_source_sha256']
case_path = LAB / 'configs/resume_policy_counterexample_probe_v1.json'
case = json.loads(case_path.read_text())['cases'][0]
token = (case['prompt'] + case['generated'])[12115]
model = proof.BASE / 'model.safetensors'
with safe_open(str(model), framework='pt', device='cpu') as checkpoint:
    embedding = checkpoint.get_slice('model.language_model.embed_tokens.weight')[token:token + 1]
    weight = checkpoint.get_tensor('model.language_model.layers.0.input_layernorm.weight')
assert embedding.shape == (1, 5376) and weight.shape == (5376,)
assert embedding.dtype == weight.dtype == torch.bfloat16
scale = torch.tensor(math.sqrt(5376), dtype=torch.bfloat16)
inputs = embedding * scale
normalized = inputs.float() * torch.rsqrt(inputs.float().square().mean(-1, keepdim=True) + 1e-6)
preweight_round = normalized.to(torch.bfloat16) * weight
end_round = (normalized * weight.float()).to(torch.bfloat16)
# Emulate literal421's six FP32 per-lane additions at R0_BLOCK=1024.
# CPU sum/rsqrt do not qualify Triton's GPU reduction or libdevice rounding.
lanes = torch.zeros((1, 1024), dtype=torch.float32)
for start in range(0, 5376, 1024):
    part = inputs[:, start:start + 1024].float().square()
    lanes[:, :part.shape[1]] += part
literal_formula = (inputs.float() * torch.rsqrt(lanes.sum(-1, keepdim=True) / 5376 + 1e-6)).to(torch.bfloat16) * weight

def compare(left, right):
    delta = (left.float() - right.float()).abs()
    assert torch.isfinite(delta).all()
    return {'exact_equal': torch.equal(left, right), 'changed_values': int(delta.count_nonzero()),
        'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}

checks = {'saved_embedding_output_vs_exact_token_scaled_embedding': compare(saved['0'], inputs),
    'saved_fused_norm_output_vs_Marlin_input_same_buf3': compare(saved['1'], saved['2']),
    'validated_Marlin_input_vs_CPU_BF16_preweight_round_formula': compare(saved['2'], preweight_round),
    'validated_Marlin_input_vs_CPU_FP32_weight_end_round_formula': compare(saved['2'], end_round),
    'validated_Marlin_input_vs_CPU_literal421_R0BLOCK1024_arithmetic_emulation': compare(saved['2'], literal_formula)}
tree = ast.parse(source.read_text())
calls = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'call']
statements = [node for call in calls for node in ast.walk(call) if isinstance(node, ast.stmt)
    and selected[0]['compiled_line'] < node.lineno < selected[2]['compiled_line']]
intervening_buf3 = [ast.unparse(node) for node in statements if any(isinstance(v, ast.Name) and v.id == 'buf3' for v in ast.walk(node))]
pins = [Path(__file__), receipt_path, artifact, source, case_path,
    LAB / 'reports/root_current_model_full_hash_and_identity_resume_v2.json',
    LAB / 'adapters/actor93_norm_audit_literal5376_kernel_v1.py',
    LAB / 'adapters/qat_actor_literal_norm_forward_v1.py',
    ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py']
report = {'status': 'CPU_first_validated_endpoint_and_trace_inconsistency_observed', 'CUDA_initialized': torch.cuda.is_initialized(),
    'query_position': 12115, 'physical_M': 1, 'query_token_id': token, 'source_sha256': {str(p): proof.digest(p) for p in pins},
    'checkpoint_reads': {'embedding_rows': 1, 'norm_vectors': 1, 'tensor_bytes': embedding.numel() * 2 + weight.numel() * 2,
        'embedding_sha256': proof.tensor_sha(embedding), 'norm_weight_sha256': proof.tensor_sha(weight),
        'full_hash_reused': True, 'full_model_loaded': False},
    'checks': checks, 'normalizer_BF16': float(scale), 'intervening_generated_statements_using_buf3': intervening_buf3,
    'earliest_validated_endpoint': 'Layer0 QKV Marlin input; bitwise matches independently reconstructed exact-token BF16 preweight-round formula.',
    'valid_same_captured_input_compiled_norm_pair': False,
    'reason': 'The captured scaled-embedding output is not the intended exact-token input, and the saved fused norm output disagrees with its unchanged same-buf3 Marlin consumer. Those Triton row-copy buffers cannot qualify an actual norm comparison.',
    'CPU_literal_scope': 'Only arithmetic emulation on the independently reconstructed exact checkpoint input. Actual literal421 CUDA kernel was not executed; CPU reduction/rsqrt do not prove GPU equality.',
    'conclusion': 'No layer0 norm math fix justified. BF16 preweight-round formula matches the validated consumer; FP32 weight multiplication fails exactness. Trace output provenance must be repaired before using the other Triton buffers for first-divergence claims.',
    'optimizer_admission': False, 'policy_qualified': False}
assert report['CUDA_initialized'] is False
output = LAB / 'reports/fresh_actor_layer0_embedding_norm_CPU_v1.json'
with output.open('x') as stream:
    json.dump(report, stream, indent=2, sort_keys=True)
    stream.write('\n')
print(json.dumps({'report': str(output), 'sha256': proof.digest(output), 'checks': checks,
    'checkpoint_tensor_bytes_read': report['checkpoint_reads']['tensor_bytes'], 'CUDA_initialized': False}))
