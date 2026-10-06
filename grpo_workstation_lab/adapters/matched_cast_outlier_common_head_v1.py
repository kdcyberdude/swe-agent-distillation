"""Fresh actor93 learner worst rows through the unchanged tiny tied head."""
import ast
import inspect
from types import FunctionType

import genuine_outlier_common_head_5090_v1 as frozen
import real5_matched_cast_first_call_v1 as first

for name, value in frozen.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

IDENT = 'MATCHEDCASTOUTLIERCOMMONHEADV1'
UNIT = 'grpo-lab-matchedcastoutliercommonheadv1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT


def validate_cpu_sources(manifest):
    expected_path = 'grpo_workstation_lab/experiments/MATCHEDCASTFIRSTCALLWORLD3V1/rank_0_worst_head_rows.pt'
    expected_reference = 'grpo_workstation_lab/experiments/MATCHEDCASTFIRSTCALLWORLD3V1/rank_0_result.json'
    if (manifest.get('head_rows_source') != expected_path
            or manifest.get('original4090_head_scores') != expected_reference
            or manifest.get('actor_arithmetic_candidate') != 'QATSERVICEV93_emulate_precision_casts_true'
            or manifest.get('optimizer_admission') is not False):
        raise ValueError('Only the fresh actor93 saved learner worst rows are admitted')
    reference = json.loads((ROOT / expected_reference).read_text())
    evidence, case = first.validate_evidence(reference['first_call_evidence'], manifest['source_sha256'])
    if (reference.get('actor_arithmetic_candidate') != evidence['actor_arithmetic_candidate']
            or reference.get('original_service_owner') != evidence['original_service_owner']
            or reference.get('actor_raw_scores') != case['server_scores']
            or reference.get('factory') != 'qat_bf16_recomputed_policy_v9'
            or reference.get('allow_bf16_reduced_precision_reduction') is not False
            or reference.get('optimizer_steps') != 0):
        raise ValueError('Fresh genuine learner/actor reference differs')
    import torch
    saved = torch.load(ROOT / expected_path, map_location='cpu', weights_only=True)
    indices = [row['action_index'] for row in reference['worst_actions']]
    targets = [case['generated'][index] for index in indices]
    if (saved['head_rows'].shape != (8, 5376) or saved['head_rows'].dtype != torch.bfloat16
            or saved['action_indices'] != indices or len(set(indices)) != 8
            or saved['target_ids'].tolist() != targets
            or manifest.get('action_indices') != indices or manifest.get('target_ids') != targets
            or reference['worst_head_rows_sha256'] != hashlib.sha256((ROOT / expected_path).read_bytes()).hexdigest()):
        raise ValueError('Actual fresh saved eight rows/targets/action indices differ')
    return indices


def gate():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    indices = tuple(manifest['resource_request']['physical_gpu_indices'])
    if indices not in ((0, 1, 5), (2, 3, 4)):
        raise ValueError('An exact original campaign GPU triplet is required')
    code = frozen.controls.gate.__code__.replace(co_consts=tuple(
        ','.join(map(str, indices)) if value == '0,1,5' else indices if value == (0,1,5) else value
        for value in frozen.controls.gate.__code__.co_consts))
    admitted = FunctionType(code, {**frozen.controls.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})()
    validate_cpu_sources(admitted)
    return admitted


class FreshRowsBinding(ast.NodeTransformer):
    def __init__(self):
        self.rows_replaced = self.gpus_replaced = 0

    def visit_Call(self, node):
        if ast.dump(node) == ast.dump(ast.parse('list(range(200, 208))', mode='eval').body):
            self.rows_replaced += 1
            return ast.copy_location(ast.parse("manifest['action_indices']", mode='eval').body, node)
        return self.generic_visit(node)

    def visit_Tuple(self, node):
        if ast.dump(node) == ast.dump(ast.parse('(0, 1, 5)', mode='eval').body):
            self.gpus_replaced += 1
            return ast.copy_location(ast.parse("manifest['resource_request']['physical_gpu_indices']", mode='eval').body, node)
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if node.value == 'vs_common_5090_reducedFalse_M8':
            return ast.copy_location(ast.Constant('vs_common_GPU_reducedFalse_M8'), node)
        if node.value == 'Three exact campaign5090 GPU UUIDs required':
            return ast.copy_location(ast.Constant('Three exact campaign GPU UUIDs required'), node)
        return node


_source = ast.parse(inspect.getsource(frozen.run))
_binding = FreshRowsBinding()
_source = ast.fix_missing_locations(_binding.visit(_source))
if (_binding.rows_replaced, _binding.gpus_replaced) != (1, 1):
    raise ValueError('Frozen common-head source no longer matches the two exact binding sites')
_namespace = {}
exec(compile(_source, __file__, 'exec'), globals(), _namespace)
run = _namespace['run']

if __name__ == '__main__':
    run()
